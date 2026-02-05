# -*- coding: utf-8 -*-
"""
Alejandro Rodriguez-Garcia 01/02/2026
    
    Bio-inspired attention simulator.
    OFFLINE pipeline.

"""

# Imports
import argparse
import bpy
import numpy as np
import os, sys
import cv2
from mathutils import Vector
from pathlib import Path
import json
# from bpy_extras.object_utils import world_to_camera_view


# Project paths
SIM_DIR = Path(__file__).resolve().parent         # .../activeVision/sim
PROJECT_DIR = SIM_DIR.parent                      # .../activeVision
SRC_DIR = PROJECT_DIR / "src"
# sys.path.append(str(SRC_DIR))
sys.path.insert(0, str(SRC_DIR))

import utils
from dvs_sensor_blender import Blender_DvsSensor
from event_buffer import EventBuffer
from event_display import EventDisplay

# ----------------------------
# Defaults
# ----------------------------
DEFAULT_OBJ_ID = "obj_00001"
DEFAULT_DATASET_TYPE = "toys"
DEFAULT_OBJ_PATH = PROJECT_DIR / "data" / "example" / "airplane" / "airplane_010" / "airplane_010.blend"
DEFAULT_OUTPUT_PATH = PROJECT_DIR / "out" / "offline"
DEFAULT_PARAM_PATH = SIM_DIR / "datagen_off_params.json"
DEFAULT_GPU = 1
DEFAULT_SEED = 0

def main():

    # ----------------------------
    # Read arguments
    # ----------------------------
    parser = argparse.ArgumentParser()
    parser.add_argument("--obj_id", type=str, default=str(DEFAULT_OBJ_ID))
    parser.add_argument("--dataset_type", type=str, default=str(DEFAULT_DATASET_TYPE))
    parser.add_argument("--object_path", type=str, default=str(DEFAULT_OBJ_PATH))
    parser.add_argument("--output_path", type=str, default=str(DEFAULT_OUTPUT_PATH))
    parser.add_argument("--param_path", type=str, default=str(DEFAULT_PARAM_PATH))
    parser.add_argument("--gpu", type=int, default=int(DEFAULT_GPU))
    parser.add_argument("--seed", type=int, default=int(DEFAULT_SEED))
    parser.add_argument("--debug", action="store_true", help="Enable debug outputs")

    
    # Base object orientation (degrees)
    parser.add_argument("--base_azim", type=float, default=315.0,
                    help="Base azimuth rotation around Y axis (deg)")
    parser.add_argument("--base_elev", type=float, default=30.0,
                    help="Base elevation rotation around X axis (deg)")

    # Blender passes args after '--'. Spyder typically has no '--'.
    if "--" in sys.argv:
        argv = sys.argv[sys.argv.index("--") + 1:]
    else:
        argv = []
    args = parser.parse_args(argv)
    
    # ----------------------------
    ### DEBUG MODE
    # ----------------------------
    # DEBUG_MODE = args.debug
    DEBUG_MODE = True
    
    # ----------------------------
    # Output directory structure (smart)
    # ----------------------------
    OUT_RUN = (
        Path(args.output_path)
        / str(args.obj_id)
        / f"rot_el{args.base_elev:+06.1f}_az{args.base_azim:+06.1f}"
        / f"seed_{args.seed:05d}"
        )
    
    # Define all leaf directories once
    OUT_DIRS = {
        # RGB
        "rgb_crops":      OUT_RUN / "RGB" / "crops",
        "rgb_fov_black":  OUT_RUN / "RGB" / "fov_black",
        "rgb_fov_blur":   OUT_RUN / "RGB" / "fov_blur",

        # EVENTS
        "events_crops":     OUT_RUN / "EVENTS" / "crops",
        "events_fov_black": OUT_RUN / "EVENTS" / "fov_black",
        "events_fov_blur":  OUT_RUN / "EVENTS" / "fov_blur",
        
        # tmp
        "tmp":  OUT_RUN / "tmp",
    }
    
    # Create all directories
    for d in OUT_DIRS.values():
        d.mkdir(parents=True, exist_ok=True)
    
    # DEBUG directories (optional)
    DEBUG_DIRS = None
    if DEBUG_MODE:
        OUT_DEBUG = OUT_RUN / "DEBUG"
        DEBUG_DIRS = {
            "debug_rgb":   OUT_DEBUG / "RGB_VIS",
            "debug_event": OUT_DEBUG / "EVENT_VIS",
        }

        for d in DEBUG_DIRS.values():
            d.mkdir(parents=True, exist_ok=True)    
    
    # ----------------------------
    # load datagen params (json)
    # ----------------------------
    with open(args.param_path, "r") as load_file:
        data_gen_params = json.load(load_file) 
    
    # ----------------------------
    # Set Blender Scene
    # ----------------------------
    utils.clear_scene()           
    scn = bpy.context.scene
    
    # ----------------------------
    # Set GPU
    # ----------------------------
    scn.render.engine = "CYCLES"
    scn.cycles.device = "GPU"
    utils.set_cycles_device(args.gpu, compute_device_type="CUDA")
     
    # ----------------------------        
    # Seed
    # ----------------------------
    scn.cycles.seed = args.seed
    scn.cycles.use_animated_seed = False
    
    # ----------------------------
    # Apply settings
    # ----------------------------
    render_parameters = data_gen_params["render_parameters"]
    utils.apply_settings(scn, render_parameters)
    
    # ----------------------------
    # Load object
    # ----------------------------
    print("Using object .blend:", str(args.object_path))
    obj = utils.load_obj(scn, args.object_path, args.dataset_type)
    
    # clear normals
    bpy.ops.mesh.customdata_custom_splitnormals_clear()
    # recompute normals
    bpy.ops.object.editmode_toggle()
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.editmode_toggle()  
    
    ### rescaling object to fit well in unit cube
    vertices = np.array([v.co for v in obj.data.vertices])
    obj.scale = obj.scale * 0.45 / np.max(np.abs(vertices))
    bpy.ops.object.transform_apply(scale=True, location=True, rotation=True)

    ### object orientation
    obj.location = Vector((0.0, 0.0, 0.0))
    utils.apply_rot(obj, "Y", args.base_azim)
    utils.apply_rot(obj, "X", args.base_elev)
    bpy.ops.object.transform_apply(scale=False, location=False, rotation=True)
    # angular velocities
    omega_az = 0 # Y (azimuth angular vel)
    omega_el = 0 # X (elevation angular vel)

    # ----------------------------
    # Light
    # ----------------------------
    light_params = data_gen_params["light_parameters"]
    utils.make_area_lamp(
       light_params["area_light_location"],
       light_params["area_light_rotation"],
       size_x=light_params["area_size_x"],
       size_y=light_params["area_size_y"],
       strength=light_params["area_strength"],
       temp=light_params["light_temperature"],
   )  
    
    # ----------------------------
    # Sensor / camera
    # ---------------------------
    dvs_params = data_gen_params["DVS_camera"]
    ppsee = Blender_DvsSensor("Sensor")
    ppsee.set_sensor(nx=dvs_params["resX"], ny=dvs_params["resY"], pp=dvs_params["pixel_pitch"])
    ppsee.set_dvs_sensor(
        th_pos=dvs_params["dvs_th_pos"], 
        th_neg=dvs_params["dvs_th_neg"], 
        th_n=dvs_params["dvs_th_noise"],
        lat=dvs_params["dvs_latency"], 
        tau=dvs_params["dvs_tau"], 
        jit=dvs_params["dvs_jitter"],
        bgnp=dvs_params["dvs_background_rate_on"], 
        bgnn=dvs_params["dvs_background_rate_off"],
        ref=dvs_params["dvs_refractory"]
    )
    ppsee.set_sensor_optics(dvs_params["focal_length"])
    ppsee.cam.data.sensor_width = dvs_params["sensor_width_mm"]
    ppsee.cam.data.sensor_height = 32 * (ppsee.def_y / ppsee.def_x)
    ppsee.set_position(dvs_params["position_world"])
    
    # Camera drift + microsaccadic camera movement
    ppsee.enable_look_at_drift_and_microsaccades(
        target_obj=obj,
        drift_sigma_deg=dvs_params["drift_sigma_deg"],
        microsaccade_rate_hz=dvs_params["microsaccade_rate_hz"],
        microsaccade_amp_deg=dvs_params["microsaccade_amp_deg"],
        microsaccade_dur_ms=dvs_params["microsaccade_dur_ms"],
        seed=args.seed,
    )
    # no movement == fading
    # ppsee.enable_look_at_drift_and_microsaccades(
    #     target_obj=obj,
    #     drift_sigma_deg=[0,0],
    #     microsaccade_rate_hz=0,
    #     microsaccade_amp_deg=dvs_params["microsaccade_amp_deg"],
    #     microsaccade_dur_ms=dvs_params["microsaccade_dur_ms"],
    #     seed=args.seed,
    # )

    # Noise thresholds
    ppsee.init_thresholds()
    NOISE_POS = PROJECT_DIR / "data" / "lux" / dvs_params["noise_pos"]
    NOISE_NEG = PROJECT_DIR / "data" / "lux" / dvs_params["noise_neg"]
    if os.path.exists(NOISE_POS) and os.path.exists(NOISE_NEG):
        ppsee.init_bgn_hist(NOISE_POS, NOISE_NEG)
    else:
        print("WARNING: noise hist files not found; continuing without init_bgn_hist")

    # Render camera
    if ppsee.cam.name not in scn.collection.objects:
        scn.collection.objects.link(ppsee.cam)
    scn.camera = ppsee.cam
    
    # ----------------------------
    # Event pipeline
    # ----------------------------
    sim_params = data_gen_params["Simulation"]
    
    # Clock
    num_frames = sim_params["num_frames"]
    fps = sim_params["fps"] # 1000 frames per second
    dt = 1.0 / float(fps) # simulation dt (s)
    dvs_dt = int(round(dt * 1e6)) # sensor dt (us)
    
    # Event buffer (t, x, y, p)
    ev = EventBuffer(sim_params["ev_buffer"])
    ed = EventDisplay("Events", 
                      ppsee.def_x, 
                      ppsee.def_y,
                      sim_params["evDisplay_buffer"],  # us
                      render=sim_params["evDisplay_render"], 
                      display_time=True)
    
    # prealocation storage
    traj = np.zeros((num_frames, 3), dtype=np.float64) # [t,x,y]

    # initializations
    dvs_initialized = False
    ev_png_idx = 0
    
    for p in range(num_frames):
        # Update internal drift/microsaccade timing
        ppsee.update_time(dt)
        
        # --- ROTATE OBJECT (global rotation) ---
        utils.apply_rot(obj, "Y", omega_az * dt)
        utils.apply_rot(obj, "X", omega_el * dt)
        
        # Scanpath
        tgt_w = obj.matrix_world.translation
        x_px, y_px = utils.world_to_pixel(scn, ppsee.cam, tgt_w, ppsee.def_x, ppsee.def_y)
        traj[p, 0] = p * dvs_dt # time (us)
        traj[p, 1] = x_px       # x (pixels)
        traj[p, 2] = y_px       # y (pixels)
        
        ### RGB RENDER ###
        if DEBUG_MODE:
            frame_path = DEBUG_DIRS["debug_rgb"] / f"frame_{p:05d}.png"
        else:
            frame_path = OUT_DIRS["tmp"] / "tmp_frame.png"
        
        scn.render.filepath = str(frame_path)
        bpy.ops.render.render(write_still=1)
        
        im_bgr = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        if im_bgr is None:
            raise RuntimeError(f"Could not read render: {frame_path}")
        if DEBUG_MODE:
            im_vis = im_bgr.copy()
            t_s = p * dt  # sec
            cv2.putText(
                im_vis,
                f"{t_s:7.3f} s",
                (5, 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA
                )           
            cv2.imshow("Blender", im_vis)
            cv2.waitKey(1)
            
        # ----------------------------
        # DVS EVENTS
        # ----------------------------
        
        # Convert the image from uint8, such that 255 = 1e4, representing 10 klux
        L = cv2.cvtColor(im_bgr, cv2.COLOR_RGB2LUV)[:, :, 0] / 255.0 * 1e4
        
        if not dvs_initialized:
            # initialize the internal state of the DVS with a reference image
            ppsee.init_image(L)
            dvs_initialized = True
        else:
            # generate DVS events from the change of luminance since the last frame
            pk = ppsee.update(L, dvs_dt)
            
            # ----------------------------
            # ATTENTION
            # ----------------------------
            # To be continued ...    
            
            ### DVS EVENT DISPLAY ###
            if DEBUG_MODE:
                # update event display (visualization)
                did_render = ed.update(pk, dvs_dt)

                if did_render:
                    # save png only when display has a new frame
                    eventsDisplay_path = DEBUG_DIRS["debug_event"] / f"events_{ev_png_idx:05d}.png"
                    ed.save_png(str(eventsDisplay_path))
                    ev_png_idx += 1
                    
            ### Store all generated events in the global event buffer
            ev.increase_ev(pk)
            
    # Destroy cv2
    cv2.destroyAllWindows()

    # Saving
    if DEBUG_MODE:
        ev_path = OUT_DEBUG / "events.dat"
        ev.write(str(ev_path), width=ppsee.def_x, height=ppsee.def_y)
        traj_path = OUT_DEBUG / "traj_txy.dat"
        np.savetxt(str(traj_path),
                   traj,
                   fmt=["%.0f", "%.6f", "%.6f"],
                   header="t_us x_px y_px",
                   comments=""
                   )
        
        # optional quick plot (PNG)
        scan_png = OUT_DEBUG / "scanpath.png"
        utils.plot_scanpath(traj[:,1:3], 
                            t=traj[:,0]*1e-6, 
                            W=ppsee.def_x, 
                            H=ppsee.def_y, 
                            ROI=True, 
                            out_png=str(scan_png)
                            )
        utils.pngs_to_gif(DEBUG_DIRS["debug_rgb"], DEBUG_DIRS["debug_rgb"] / "render_rgbs.gif", fps=20.0, pattern="frame_*.png")
        utils.pngs_to_gif(DEBUG_DIRS["debug_event"] , DEBUG_DIRS["debug_event"] / "render_events.gif", fps=20.0, pattern="events_*.png")
        
if __name__ == "__main__":
    main()
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    


