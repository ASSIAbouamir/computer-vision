# Crowd behaviour analysis: video tracking and simulation

This project detects and tracks pedestrians in a video, describes the crowd with a graph, flags unusual moments, and runs a simple agent-based simulation next to it.

Group project by **Hakima Elakil**, **Hadiza Assoumana Souley** and **Assia Bouamir**.

| Tracked people as a graph | Metrics over 50 frames |
|---|---|
| ![Frame 30 with graph nodes at people's feet](output_results/graph_0030.png) | ![Density, clustering and speed curves](output_results/metrics_plot.png) |

## Pipeline

1. **Detection**: YOLOv8n finds people in each frame (`pipeline/detection.py`).
2. **Tracking**: boxes are matched from one frame to the next by overlap (`pipeline/tracking.py`).
3. **Graph**: two people closer than 50 pixels are linked (`pipeline/graph.py`).
4. **Metrics**: graph density, clustering, number of groups, average speed and direction entropy (`pipeline/metrics.py`).
5. **Unusual moments**: fixed rules and an Isolation Forest (`pipeline/anomaly.py`).
6. **Simulation**: moving agents built with Mesa, with a normal and a panic scenario (`simulation/`).

The two notebooks, `Tracking_full_pipeline.ipynb` and `Systeme_multi_agent.ipynb`, contain the original experiments. Sample videos are in `video_simulation/`.

## Run it

The repository is close to 1 GB because it includes video frames. This gets the code and one camera view only:

```bash
git clone --filter=blob:none --sparse https://github.com/ASSIAbouamir/computer-vision.git
cd computer-vision
git sparse-checkout set pipeline simulation Crowd_PETS09/S2/L1/Time_12-34/View_001
pip install -r requirements.txt
python main.py
```

Results go to `output_results/`. To use other images or a video file, set the `VIEW_PATH` environment variable.

`app.py` is an earlier single-file version written for Kaggle and Colab. Its paths must be changed before it runs elsewhere.

## Tests

```bash
python test_pipeline.py
python test_mesa_simulation.py
```

They check tracking, graph, metrics and simulation with random boxes instead of YOLO.

## Limits

- Only the first 50 frames of one camera view are processed.
- The "real vs simulated" plot is not a true comparison. Video density is the share of linked pairs in the graph, while simulated density is people per unit of area. Simulated speed is a fixed value.
- Detection and tracking accuracy have not been measured against ground truth.

## Data

Frames come from the PETS 2009 benchmark, sequence S2/L1.
