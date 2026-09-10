# FOVEA-4K Simulator
 Bio-inspired active vision simulator of 3D objects.

 This codebase implements a camera-coupled DVS sensor whose pose is driven by a composite “oculomotor” model with (i) fixational eye-movement dynamics (**drift** and **microsaccades**) and (ii) goal-directed **attention saccades**. The simulator operates online in closed loop and generates **foveated representations** in both frame space and event space.

<table>
  <tr>
    <td align="center">
      <b>RGB simulation</b><br>
      <img src="assets/airplante_010/rot_el+030.0_az+315.0/DEBUG/RGB_VIS/render_rgbs.gif">
    </td>
    <td align="center">
      <b>Events simulation</b><br>
      <img src="assets/airplante_010/rot_el+030.0_az+315.0/DEBUG/EVENT_VIS/render_events.gif">
    </td>
  </tr>

  <tr>
    <td colspan="2" align="center">
      <b>Attention-driven sampling</b><br>
      <img src="assets/airplante_010/rot_el+030.0_az+315.0/DEBUG/ATT_VIS/attention_debug.gif" width="256">
    </td>
  </tr>

  <tr>
    <td align="center">
      <b>Foveated RGB</b><br>
      <img src="assets/airplante_010/rot_el+030.0_az+315.0/RGB/fov_blur/rgb_fov_blur.gif">
    </td>
    <td align="center">
      <b>Foveated events</b><br>
      <img src="assets/airplante_010/rot_el+030.0_az+315.0/EVENTS/fov_events/ev_fov.gif">
    </td>
  </tr>
</table>

## Installation
FOVEA-4K Simulator has been tested with Python 3.11 in a dedicated Conda environment.

Create and activate the environment:
```bash
conda create -n attNeuromorphic python=3.11 
conda activate attNeuromorphic
```

Install the tested PyTorch and CUDA configuration:
```bash
conda install -y pytorch==2.3.1 torchvision==0.18.1 pytorch-cuda=12.1 -c pytorch -c nvidia
```

Install the remaining Python dependencies:
```bash
pip install -r requirements.txt
```

Finally, install OpenCV and the Blender Python API without resolving additional dependencies:
```bash
pip install --no-deps opencv-python==4.11.0.86 
pip install --no-deps bpy==5.0.1
```

Optionally, Spyder can be installed for interactive development:
```bash
conda install spyder
```

## Running the simulation

The main entry point is:
```bash
python wrapper.py
```
By default, this runs the complete FOVEA-4K generation pipeline over the 4,000 indexed objects using the standard online simulation configuration. Each object is initialized at an azimuth of 315° and an elevation of 30°, and is simulated for 18.851 s, producing 126 sequential foveations connected by 125 camera actions. Outputs are stored under: `out/FOVEA-4K/sweep_00000/`.

For a lightweight sanity check using a single example airplane and the example simulation configuration:
```bash
python wrapper.py --index_json data/jsons/toys_dict_example_airplane.json --sweep_root out/example --param_path sim/datagen_ex_params.json --debug
```
This writes the corresponding test output under `out/example/FOVEA-4K/sweep_00000/` and the `--debug` flag allows diagnostic outputs useful for inspecting the simulation.

The simulation can be further configured from the command line. For example:
```bash
python wrapper.py \
  --start <start_idx> \
  --end <end_idx> \
  --seed <seed> \
  --gpu <gpu_id> \
  --sweep_root <output_root> \
  --objects_dir <objects_dir> \
  --index_json <index_json> \
  --param_path <param_path> \
  --dataset_type <dataset_type> \
  --azimuths <azimuth_1> <azimuth_2> ... \
  --elevations <elevation_1> <elevation_2> ... \
  --sweep_name <sweep_name> \
  --debug
```

Available arguments are:

- `--start`: first object index to process. Default: `0`.
- `--end`: exclusive upper bound of the object range, following Python slicing `[start, end)`. Defaults to all remaining objects.
- `--seed`: simulation seed. It also determines the default sweep name, e.g. `seed=0` produces `sweep_00000`.
- `--objects_dir`: root directory containing the 3D object files.
- `--index_json`: JSON index defining which objects are included in the simulation.
- `--sweep_root`: parent directory in which the `FOVEA-4K/sweep_<seed>` output structure is created.
- `--param_path`: JSON file containing the simulation parameters.
- `--dataset_type`: dataset convention used to interpret the object directory structure. Supported options include `toys`, `modelnet`, and `shapenet`.
- `--gpu`: GPU index used for rendering.
- `--azimuths`: one or more initial object azimuths in degrees.
- `--elevations`: one or more initial object elevations in degrees.
- `--sweep_name`: optional explicit name for the sweep directory. If omitted, it is derived from the seed.
- `--debug`: enables additional diagnostic outputs.


