# Path_Planners

A collection of path planning algorithms implemented from scratch in Python. Designed for learning and experimentation with grid-based, non-holonomic, and sampling-based planners using a 2D occupancy grid and OpenCV.

---

## Highlights

- Clear, educational implementations: Dijkstra, Hybrid A*, RRT, and RRT*.
- Visual feedback: Live exploration visualizations and saved videos/images.
- Reproducible outputs: Path node lists and result images/videos saved to each planner's `results/` directory.
- Portable: Maps and resources are loaded relative to each script's location.

---

## Implemented Planners

- Dijkstra — Grid-based optimal shortest path
- Hybrid A* — Non-holonomic A* with motion primitives and costmap inflation
- RRT — Rapidly-Exploring Random Tree (fast exploration)
- RRT* — Asymptotically optimal RRT with rewiring and optional smoothing

---

## Requirements

- Python 3.10+
- numpy
- opencv-python

Install dependencies:

```bash
pip install numpy opencv-python
```

(Optionally create a virtual environment for isolation.)

---

## Quick Start

Run any planner from the project root. Example:

```bash
# Dijkstra
python Dijkstra/dijkstra_algo.py

# Hybrid A*
python Hybrid_A_Star/Hybrid_a_star.py

# RRT
python RRT/RRT.py

# RRT*
python RRT_Star/RRT_Star.py
```

Each script will display a live visualization and write outputs into the planner's `results/` folder.

---

## Repository Structure

```text
Path_Planners/
├─ Dijkstra/
│  ├─ dijkstra_algo.py
│  └─ results/
│     ├─ dijkstra_exploration.mp4
│     ├─ dijkstra_path_nodes.txt
│     └─ dijkstra_final_path.png
├─ Hybrid_A_Star/
│  ├─ Hybrid_a_star.py
│  └─ results/
│     ├─ hybrid_astar_exploration.mp4
│     ├─ hybrid_astar_path_nodes.txt
│     ├─ hybrid_astar_final_path.png
│     └─ hybrid_astar_path_on_costmap.png
├─ RRT/
│  ├─ RRT.py
│  └─ results/
│     ├─ rrt_exploration.mp4
│     ├─ rrt_path_nodes.txt
│     └─ rrt_final_path.png
├─ RRT_Star/
│  ├─ RRT_Star.py
│  └─ results/
│     ├─ rrt_star_exploration.mp4
│     ├─ rrt_star_path_nodes.txt
│     ├─ rrt_star_smoothed_path_nodes.txt
│     ├─ rrt_star_final_path.png
│     └─ rrt_star_smoothed_path.png
└─ README.md
```

---

## Outputs (videos and final path images)

### Dijkstra
- Exploration video: [Dijkstra exploration video](Dijkstra/results/dijkstra_exploration.mp4)
- Final path image:

  ![Dijkstra final path](Dijkstra/results/dijkstra_final_path.png)

- Path nodes: `Dijkstra/results/dijkstra_path_nodes.txt`

### Hybrid A*
- Exploration video: [Hybrid A* exploration video](Hybrid_A_Star/results/hybrid_astar_exploration.mp4)
- Final path image:

  ![Hybrid A* final path](Hybrid_A_Star/results/hybrid_astar_final_path.png)

- Path on costmap:

  ![Hybrid A* path on costmap](Hybrid_A_Star/results/hybrid_astar_path_on_costmap.png)

- Path nodes: `Hybrid_A_Star/results/hybrid_astar_path_nodes.txt`

### RRT
- Exploration video: [RRT exploration video](RRT/results/rrt_exploration.mp4)
- Final path image:

  ![RRT final path](RRT/results/rrt_final_path.png)

- Smoothed final path image:

  ![RRT smoothed path](RRT/results/rrt_smoothed_path.png)

- Path nodes: `RRT/results/rrt_path_nodes.txt`  
  (Smoothed nodes: `RRT/results/rrt_smoothed_path_nodes.txt`)

### RRT_Star
- Exploration video: [RRT* exploration video](RRT_Star/results/rrt_star_exploration.mp4)
- Final path image:

  ![RRT* final path](RRT_Star/results/rrt_star_final_path.png)

- Smoothed final path image:

  ![RRT* smoothed path](RRT_Star/results/rrt_star_smoothed_path.png)

- Path nodes: `RRT_Star/results/rrt_star_path_nodes.txt`  
  (Smoothed nodes: `RRT_Star/results/rrt_star_smoothed_path_nodes.txt`)

---

## Notes

- Output files in `results/` are overwritten on each run by design.
- To make runs reproducible, set random seeds where applicable.
- For performance or smoother paths, adjust planner parameters (sampling rate, step sizes, smoothing options).

---
