# ActiveVisSim
 Bio-inspired active vision simulator of 3D objects.

This codebase implements a **camera-coupled DVS sensor** whose pose is driven by a composite “oculomotor” model with (i) fixational dynamics **drift** and **microsaccades**, and (ii) goal-directed **attention saccades**. The online script additionally computes **foveated representations** in both frame space and event space.

The intended usage pattern is:

- **Online pipeline**: drift + microsaccades + attention-driven saccades (closed-loop active vision).

---

## Running the simulation

The main entry point is under scripts:

```bash
python wrapper.py --start <start_idx> --end <end_idx>

```
(The simulation follows a (start, end] interval; where start is exlusive and end inclusive)



