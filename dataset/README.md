# Build Online-MMSI

## 1. Prepare source files

Use Python 3.9+ and install FFmpeg with `ffmpeg` and `ffprobe` on your PATH. Run the commands below from the repository root.

- Get the anonymized and labeled transcripts, game metadata and train/test splits from the [MMSI benchmark](https://github.com/sangmin-git/MMSI#datasets).
- Prepare the [Werewolf Among Us](https://huggingface.co/datasets/bolinlai/Werewolf-Among-Us) game videos. Even in `metadata` mode, the builder uses `ffprobe` to find the end of the last utterance in a game.
- For `--video-mode overlay`, also get the [aligned player keypoints](https://github.com/sangmin-git/MMSI#datasets). Only load trusted NPY files.

Use the game segments described in the upstream video instructions. In Ego4D, retain the part number after the game ID. All clip times refer to the start of the corresponding game segment. For YouTube, keep repeated spaces in MP4 names. Each space corresponds to a `#` in the annotation filenames.

Arrange the files for the chosen source under `--data-root`. The example shows Ego4D. For YouTube use `mmsi/youtube`, `werewolf/Youtube` and `keypoints/keypoints_youtube`.

```text
data/
├── mmsi/ego4d/
│   ├── data_split.json
│   ├── meta_data/<source>.json
│   └── transcripts/
│       ├── anonymized/<game>.txt
│       └── anonymized_labeled/<game>.txt
├── werewolf/Ego4D/<game>.mp4
└── keypoints/keypoints_ego4d/
    ├── reference_timestamps.json
    └── <game>.npy
```

## 2. Build the dataset

Run [`build_online_mmsi.py`](build_online_mmsi.py) with `--past-length 5` to include up to five previous utterances plus the target. The default is 10 previous utterances.

### Generate a video with player overlays

`--video-mode overlay` calls [`overlay.py`](overlay.py) to draw player IDs, colored boxes and upper-body keypoints at 5 fps. This example creates one Ego4D MPP training clip and saves its keypoints alongside the MP4.

```bash
python3 -m pip install -r dataset/requirements.txt
python3 dataset/build_online_mmsi.py \
  --data-root data \
  --dataset-name ego4d --task MPP --splits train \
  --past-length 5 --fore-length 5 \
  --video-mode overlay \
  --save-keypoints --max-samples 1 \
  --output-root build/ego4d-mpp-h5
```

### Generate annotations for all tasks

```bash
python3 dataset/build_online_mmsi.py \
  --data-root data \
  --dataset-name all --task all --splits train test \
  --past-length 10 --fore-length 5 \
  --video-mode metadata \
  --output-root build/online-h10
```

### Arguments

| Argument | Description |
|---|---|
| `--data-root` | Source directory containing `mmsi/`, `werewolf/` and optional `keypoints/`. Defaults to `data/`. |
| `--dataset-name` | Video source. Choose `ego4d` (default), `youtube` or `all`. |
| `--task` | Predict a mentioned player (`MPP`), a pronoun’s referent (`PCR`) or the addressee (`STI`, default). Use `all` for all three. |
| `--splits` | Process `train` (default), `test` or both with `train test`. |
| `--past-length` | Maximum number of utterances before the target. Minimum 1, default 10. |
| `--fore-length` | Maximum number of future utterances in the assistant answer only. Defaults to 5. Set to 0 for player prediction alone. |
| `--video-mode` | `metadata` (default) writes annotations only. `cut` also saves plain clips. `overlay` saves clips with player annotations. |
| `--save-keypoints` | Also save a synchronized NPZ file for each clip in `overlay` mode. |
| `--max-samples` | Limit examples per source, task and split. Omit to process all valid examples. |
| `--exclude-ambiguous` | Skip partial-word masks and examples with multiple targets. |
| `--output-root` | New directory for generated files. Defaults to `<data-root>/build/<video-mode>`. |
| `--from-metadata` | Reuse existing CSV and training JSON files from a directory with fixed windows. Omit `--past-length`, `--fore-length` and `--exclude-ambiguous` in this mode. |

## 3. Check the output

The script creates the output directory automatically. For the overlay example, look under `build/ego4d-mpp-h5/online_mmsi_MPP_ego4d_video_forecast_text_rect_point/train/`.

| File | Contents |
|---|---|
| `metadata.csv` | Clip names, user prompts and reference answers. |
| `mllm_video_train.json` | LLaMA-Factory training messages and video paths relative to the output root. |
| `examples.jsonl` | Clip boundaries, `question`, `user_input`, `user_content`, target player and answer when building from transcripts. |
| `*.mp4` | Video clips in `cut` or `overlay` mode. |
| `*.npz` | Keypoints, upper-body keypoints and boxes with `--video-mode overlay --save-keypoints`. |

For LLaMA-Factory, set `dataset_dir` and `media_dir` to the output root containing `dataset_info.json`. The overlay example registers `online_mmsi_mpp_ego4d`.
