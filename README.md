<div align="center">

<img src="header.svg" width="100%"/>

<p>
  <img src="https://img.shields.io/badge/YOLO11n-Ultralytics-1FC8FF?style=for-the-badge&labelColor=050607"/>
  <img src="https://img.shields.io/badge/Tracker-ByteTrack-B65CFF?style=for-the-badge&labelColor=050607"/>
  <img src="https://img.shields.io/badge/OpenCV-Python-1FC8FF?style=for-the-badge&logo=opencv&logoColor=white&labelColor=050607"/>
</p>

<b>Counts how many people enter and leave a room, and how many are inside right now.</b><br/>
Detection + tracking + line crossing · faces blurred for privacy

</div>

<br/>

<p align="center">
  <img src="assets/demo.gif" width="90%"/>
</p>

## What it does

| Output | Meaning |
|:--|:--|
| **People now** | people detected in the current frame |
| **Unique people** | different track IDs seen so far |
| **In / Out** | people who crossed the entrance line / an exit line |
| **Inside** | In − Out, the current occupancy |
| **Crowd level** | LOW / MEDIUM / HIGH, or people per m² if the room area is known |

Everything is also logged frame by frame to `counts.csv`.

## Results on the sample video

The test video has **7 people**: they enter from the camera side and leave through two different doors (left and right).

| | Ground truth | Counted |
|:--|:--:|:--:|
| In | 7 | **7** ✅ |
| Out | 7 | **7** ✅ |
| Inside at the end | 0 | **0** ✅ |
| Unique people | 7 | 8 ⚠️ |

> [!NOTE]
> "Unique people" is one too high because the tracker gave one person a new ID while two people walked side by side (an *ID switch*). In / Out counts are not affected, because a crossing is counted only once per track and only after the track is confirmed.

## How it works

```mermaid
flowchart LR
    A[Video frame]:::data --> B[YOLO11n<br/>person detection]
    B --> C[ByteTrack<br/>track IDs]:::model
    C --> D{Feet point<br/>crossed a line?}:::check
    D -->|entrance line, upwards| E[IN]
    D -->|exit lines, sideways| F[OUT]
    E --> G[Inside = In − Out]:::model
    F --> G

    classDef data fill:#1FC8FF,stroke:#1FC8FF,color:#050607
    classDef check fill:#B65CFF,stroke:#B65CFF,color:#ffffff
    classDef model fill:#050607,stroke:#1FC8FF,color:#1FC8FF
```

- **Feet point, not box centre:** a person is counted when the bottom-centre of the box (their feet) crosses the line. The box centre crosses earlier because of the camera angle, which makes counts jumpy.
- **Confirmed tracks only:** a track must be seen in at least 3 frames before it can be counted, so one-frame false detections are ignored.
- **One entrance, two exits:** the magenta line is the entrance. The cyan vertical lines sit in front of the side doors.
- **Privacy:** with `--blur`, the head area of every detected person is blurred in the output video and GIF.

## Quick start

```bash
pip install -r requirements.txt
python people_counter.py --source your_video.mp4 --blur --gif demo.gif
```

Outputs: `output.mp4` (annotated video), `counts.csv` (per-frame log) and `demo.gif` (optional).

<details>
<summary><b>⚙️ Main options</b></summary>
<br/>

| Option | Default | Description |
|:--|:--:|:--|
| `--source` | `images/people.mp4` | input video |
| `--model` | `yolo11n.pt` | any YOLO weights |
| `--line` | `0.8` | entrance line height (0 = top, 1 = bottom) |
| `--direction` | `up` | movement across the entrance line that counts as IN |
| `--exit-left` / `--exit-right` | `0.1` / `0.9` | vertical exit lines; a negative value disables one |
| `--min-frames` | `3` | frames a track needs before it can be counted |
| `--tracker` | `bytetrack.yaml` | or `botsort.yaml` |
| `--area` | none | room area in m², shows density as people/m² |
| `--blur` | off | blur heads in the output |
| `--gif`, `--gif-start`, `--gif-seconds` | off | save a short GIF clip |

The line positions depend on the camera. Adjust `--line`, `--exit-left` and `--exit-right` for a new scene.

</details>

## Limitations and next steps

- [ ] **ID switches** when people walk close together. Next: try BoT-SORT with re-identification.
- [ ] **Line positions are set by hand** for each camera. Next: draw lines or zones interactively on the first frame.
- [ ] **Dense crowds:** full bodies overlap, so person detection gets harder. Next: track heads instead, using my [head detection model](https://github.com/HilalMemisoglu/head-detection-yolo11).

## Credits

Sample video: `people-detection.mp4` from [Intel IoT DevKit sample videos](https://github.com/intel-iot-devkit/sample-videos) (CC BY 4.0). The video itself is not included in this repo.

<br/>

<div align="center">

**Hilal Memişoğlu** · Software Engineering @ Istanbul Aydın University

<a href="https://github.com/HilalMemisoglu"><img src="https://img.shields.io/badge/GitHub-HilalMemisoglu-1FC8FF?style=flat-square&logo=github&labelColor=050607"/></a>
<a href="https://www.linkedin.com/in/hilal-memisoglu-72142b305"><img src="https://img.shields.io/badge/LinkedIn-Hilal%20Memisoglu-B65CFF?style=flat-square&logo=linkedin&labelColor=050607"/></a>

</div>
