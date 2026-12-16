"""Build Online-MMSI from the Werewolf videos and paired MMSI transcripts.

Run with --help for modes and paths. No model, GPU or network access is needed.
"""
import argparse
import csv
import json
import re
import subprocess
import tempfile
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
from pathlib import Path

TASKS = ("MPP", "PCR", "STI")
DATASETS = {"ego4d": "Ego4D", "youtube": "Youtube"}
PAST_LENGTH = 10
FORE_LENGTH = 5
MAX_PLAYERS = 6

# Preserve the original Online-MMSI prompt, including punctuation, spelling,
# spaces and fixed six choices even in games with fewer participants.
BACKGROUND = (
    "In the video, the red, blue, green, yellow, purple, and orange colors correspond to "
    "Player0, Player1, Player2, Player3, Player4, and Player5, respectively. "
)
QUESTIONS = {
    "STI": "Identify which player the speaker is talking to in the sentence with (To [MASK])? ",
    "PCR": "Determine which player a pronoun refers to by the speaker in the sentence with [MASK]? ",
    "MPP": "Predict which player is mentioned by name by the speaker in the sentence with [MASK]? ",
}
OPTIONS = "Output from one of the following options: Player0, Player1, Player2, Player3, Player4, and Player5. "
FIELDS = ("subset", "file_name", "video_name", "user", "assistant")
TIMESTAMP = re.compile(r"\((\d+):(\d{2})\)")
PLAYER = re.compile(r"\[Player(\d+)\]")


def get_time_in_seconds(utterance):
    match = TIMESTAMP.search(utterance)
    if not match:
        raise ValueError(f"Missing timestamp in {utterance!r}")
    minutes, seconds = map(int, match.groups())
    return minutes * 60 + seconds


def strip_timestamps(text):
    return re.sub(r' \(\d{2}:\d{2}\)', '', text)


def integer_second(value):
    return int(Decimal(str(value)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


@lru_cache(maxsize=None)
def duration(path):
    # Only the final utterance of a game has no next timestamp.
    result = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "csv=p=0", str(path),
    ], text=True)
    return float(result.strip())


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_game(root, name):
    lines = []
    for folder in ("anonymized", "anonymized_labeled"):
        path = root / "transcripts" / folder / f"{name}.txt"
        lines.append([s for s in path.read_text(encoding="utf-8").splitlines() if s.strip()])
    transcript, labeled = lines
    if len(transcript) != len(labeled):
        raise ValueError(f"{name}: transcript and label lengths differ ({len(transcript)}, {len(labeled)})")
    for i, (text, annotation) in enumerate(zip(transcript, labeled), 1):
        # A known YouTube annotation omits ')' after the time. The digits still agree.
        time = TIMESTAMP.search(text)
        if not time or not re.search(r"\(" + time[0][1:-1] + r"(?=\)|\s)", annotation):
            raise ValueError(f"{name}:{i}: transcript and label timestamps differ")
    return transcript, labeled, player_count(root, name)


@lru_cache(maxsize=None)
def player_count(root, name):
    source, game = name.split("_")[:2]
    return len(read_json(root / "meta_data" / f"{source}.json")[game]["playerNames"])


def targets(utterance, annotation, task, player_count):
    """Yield masked sentence, target and ambiguity in the original token order."""
    words = utterance.split()
    if not PLAYER.fullmatch(words[0]):
        return
    labels = annotation.split()
    if task == "STI":
        if not any(w.lower() in ("you", "your") for w in words[1:]):
            return
        brackets = re.findall(r"\[(.*?)\]", annotation)
        if annotation.rstrip().endswith("]") and brackets:
            # The historical builder counted space-delimited IDs, then took
            # the first ID. Some labels contain comma-separated groups.
            valid = {f"Player{i}" for i in range(player_count)}
            if sum(x in valid for x in brackets[-1].split()) == 1:
                ids = re.findall(r"Player\d+", brackets[-1])
                yield " ".join(words) + " (To [MASK])", ids[0], len(ids) > 1
        return

    for i, word in enumerate(words[1:], 1):
        if task == "MPP":
            name = PLAYER.match(word)
            if not name:
                continue
            target = f"Player{name[1]}"
            masked = PLAYER.sub("[MASK]", word)
        elif task == "PCR":
            # Preserve the upstream token matching and ordering, including noisy
            # annotations. Flag partial word masks separately for review.
            pronouns = [p for p in ("he", "his", "him", "she", "her") if p in word.lower()]
            label = re.search(r"Player\d+", labels[i]) if i < len(labels) else None
            if not pronouns or not label:
                continue
            target = label[0]
            masked = word.lower().replace(pronouns[-1], "[MASK]")
        else:
            raise ValueError(f"Unknown task {task}")
        yield " ".join(words[:i] + [masked] + words[i + 1:]), target, False


def examples(args):
    """Enumerate before filtering. A skipped example must not shift later clip IDs."""
    root = args.data_root / "mmsi" / args.dataset_name
    games = read_json(root / "data_split.json")[args.split]
    video_dir = args.data_root / "werewolf" / DATASETS[args.dataset_name]
    for name in games:
        transcript, labeled, count = read_game(root, name)
        source = video_dir / (name.replace("#", " ") + ".mp4")
        for i, (line, label) in enumerate(zip(transcript, labeled)):
            for masked, target, multiple in targets(line, label, args.task, count):
                yield name, source, count, transcript, i, masked, target, multiple


def make_prompt(task, history, future, target, fore_length=FORE_LENGTH):
    """Keep the same prompts for plain and annotated clips."""
    user_input = BACKGROUND + "The subtitles are: " + strip_timestamps(" ".join(history))
    q_i1 = QUESTIONS[task] + OPTIONS
    if not fore_length:  # Explicit opt-out via --fore-length 0.
        return user_input, q_i1, target + "."

    q_i2 = "Predict the upcoming conversations. "
    q_i3 = "Predict the upcomping speakers' turns. "
    a_i1 = target + ". "
    a_i2 = "The upcoming conversations:" + strip_timestamps(" ".join(future)) + ". "
    speakers = []
    for text in future:
        match = re.search(r"\[(Player\d)\]", text)
        if match:
            speakers.append(match.group(1))
    a_i3 = "The the upcomping speakers' turns: " + ", ".join(speakers) + " "
    return user_input, q_i1 + q_i3 + q_i2, a_i1 + a_i3 + a_i2


def format2llamafactory(meta_list, dataset_name, split, split_dir):
    records = [
        {
            "messages": [
                {"role": "user", "content": "<video>" + row["user"]},
                {"role": "assistant", "content": row["assistant"]},
            ],
            "videos": [f"{dataset_name}/{split}/{row['file_name']}"],
        }
        for row in meta_list
    ]
    write_json(split_dir / f"mllm_video_{split}.json", records)


def cut_video(source, start, end, dest):
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-n", "-ss", str(start), "-i", str(source),
        "-t", str(end - start), "-map", "0:v:0", "-map", "0:a:0?", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(dest),
    ], check=True)


def renderer(args):
    if args.video_mode == "overlay":
        if __package__:
            from .overlay import Overlay
        else:
            from overlay import Overlay
        return Overlay(args)
    return None


def hub_subset(args):
    pattern = f"online_mmsi_{args.task}_{args.dataset_name}_*"
    folders = [p for p in args.from_metadata.glob(pattern) if p.is_dir()]
    if len(folders) != 1:
        raise ValueError(f"Expected one {pattern} folder under {args.from_metadata}")
    return folders[0]


def clip_bounds(filename):
    """Parse from the right because game names can include underscores and spaces."""
    if Path(filename).name != filename or "/" in filename or "\\" in filename:
        raise ValueError(f"Expected a clip basename: {filename}")
    parts = Path(filename).stem.rsplit("_", 4)
    if not filename.endswith(".mp4") or len(parts) != 5 or not parts[0]:
        raise ValueError(f"Invalid Online-MMSI filename: {filename}")
    mask, index, start, end = map(int, parts[1:])
    if not 0 <= start <= mask <= end or start == end or index < 0:
        raise ValueError(f"Invalid clip bounds: {filename}")
    return parts[0], start, end


def from_metadata(args, dataset_name, dest):
    """Preserve the Hub's original CSV and chat text, which may differ from each other."""
    folder = args.from_metadata / dataset_name / args.split
    with (folder / "metadata.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))[:args.max_samples]
    if not rows:
        raise ValueError(f"No samples in {folder}")
    files = [row["file_name"] for row in rows]
    if len(files) != len(set(files)):
        raise ValueError(f"Duplicate clips in {folder}")
    if args.split == "train":
        records = read_json(folder / "mllm_video_train.json")
        chats = {record["videos"][0]: record for record in records}
        if len(chats) != len(records):
            raise ValueError(f"Duplicate training video paths in {folder}")
        selected = []
        for filename in files:
            relative = f"{dataset_name}/train/{filename}"
            if relative not in chats or chats[relative]["videos"] != [relative]:
                raise ValueError(f"Expected one video for {relative}")
            selected.append(chats[relative])
        write_json(dest / "mllm_video_train.json", selected)
    write_csv(dest, rows)
    overlay = renderer(args)
    for filename in files:
        stem, start, end = clip_bounds(filename)
        source = args.data_root / "werewolf" / DATASETS[args.dataset_name] / (stem + ".mp4")
        if overlay:
            name = stem.replace(" ", "#")
            count = player_count(args.data_root / "mmsi" / args.dataset_name, name)
            overlay.render(name, count, source, start, end, dest / filename)
        elif args.video_mode == "cut":
            cut_video(source, start, end, dest / filename)
    print(f"{dataset_name}/{args.split}: {len(files)} samples from Hub metadata", flush=True)


def write_csv(dest, rows):
    with (dest / "metadata.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def build_split(args, dataset_name, dest):
    rows, counts = [], Counter()
    overlay = renderer(args)
    trace = dest / "examples.jsonl"
    with trace.open("w", encoding="utf-8") as log:
        for idx, (name, source, count, text, i, masked, target, multiple) in enumerate(examples(args)):
            if i == 0:
                counts["no_history"] += 1
                continue
            if target not in {f"Player{n}" for n in range(count)} or count > MAX_PLAYERS:
                raise ValueError(f"{name}:{i + 1}: inconsistent player count or target {target}")
            left = max(i - args.past_length, 0)
            start = get_time_in_seconds(text[left])
            mask = get_time_in_seconds(text[i])
            end = get_time_in_seconds(text[i + 1]) if i + 1 < len(text) else duration(source)
            if end <= start:
                counts["empty_clip"] += 1
                continue
            if not start <= mask <= end:
                # Some overlapping turns are transcribed out of timestamp order.
                # Do not expand the window or renumber later examples.
                counts["out_of_order"] += 1
                continue
            filename = f"{source.stem}_{mask}_{idx}_{start}_{integer_second(end)}.mp4"
            flags = []
            if multiple:
                flags.append("multiple_targets")
            if mask == end:
                flags.append("shared_timestamp")
            if re.search(r"[a-zA-Z]\[MASK\]|\[MASK\][a-zA-Z]", masked):
                flags.append("partial_word_mask")
            counts.update(flags)
            if args.exclude_ambiguous and (multiple or "partial_word_mask" in flags):
                counts["excluded"] += 1
                continue
            history = text[left:i] + [masked]
            future = text[i + 1:i + 1 + args.fore_length]
            user_input, question, answer = make_prompt(
                args.task, history, future, target, args.fore_length,
            )
            output = dest / filename
            if overlay:
                overlay.render(name, count, source, start, end, output)
            elif args.video_mode == "cut":
                cut_video(source, start, end, output)

            user = user_input + "\n\n" + question
            rows.append(dict(subset=dataset_name, file_name=filename, video_name=filename,
                             user=user, assistant=answer))
            log.write(json.dumps({
                "source_video": source.name, "line": i + 1, "data_idx": idx, "file_name": filename,
                "start_time": start, "mask_time": mask, "end_time": end, "flags": flags,
                "task": args.task, "question": question, "user_input": user_input,
                "user_content": "<video>" + user, "target_player": target, "assistant": answer,
            }, ensure_ascii=False) + "\n")
            if args.max_samples is not None and len(rows) >= args.max_samples:
                break

    if not rows:
        raise ValueError(f"No valid examples in {dataset_name}/{args.split}")
    write_csv(dest, rows)
    if args.split == "train":
        format2llamafactory(rows, dataset_name, args.split, dest)
    print(f"{dataset_name}/{args.split}: {len(rows)} samples, {dict(counts)}", flush=True)


def build(args):
    root = args.output_root.resolve()
    if root.exists():
        raise FileExistsError(f"Choose a new --output-root to avoid replacing {root}")
    root.parent.mkdir(exist_ok=True, parents=True)
    registry = {}
    # Move the result into place only after every requested split succeeds.
    with tempfile.TemporaryDirectory(dir=root.parent, prefix=".online-mmsi-") as tmp:
        for source in DATASETS if args.dataset_name == "all" else [args.dataset_name]:
            for task in TASKS if args.task == "all" else [args.task]:
                variant = "raw" if args.video_mode == "cut" else "text_rect_point"
                name = f"online_mmsi_{task}_{source}_video_forecast_{variant}"
                for split in args.splits:
                    cfg = argparse.Namespace(**vars(args))
                    cfg.dataset_name, cfg.task, cfg.split = source, task, split
                    subset = hub_subset(cfg).name if cfg.from_metadata else name
                    dest = Path(tmp) / subset / split
                    dest.mkdir(parents=True)
                    if cfg.from_metadata:
                        from_metadata(cfg, subset, dest)
                    else:
                        build_split(cfg, subset, dest)
                    if split == "train":
                        registry[f"online_mmsi_{task.lower()}_{source}"] = {
                            "file_name": f"{subset}/train/mllm_video_train.json",
                            "formatting": "sharegpt",
                            "columns": {"messages": "messages", "videos": "videos"},
                            "tags": {"role_tag": "role", "content_tag": "content",
                                     "user_tag": "user", "assistant_tag": "assistant"},
                        }
        if registry:
            write_json(Path(tmp) / "dataset_info.json", registry)
        Path(tmp).rename(root)
    print(f"Output: {root}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"), help="Root for mmsi, werewolf and keypoints")
    parser.add_argument("--from-metadata", type=Path, help="Use downloaded Hub rows and fixed time bounds instead of rebuilding")
    parser.add_argument("--save-keypoints", action="store_true", help="Save synchronized NPZ files with --video-mode overlay")
    parser.add_argument("--output-root", type=Path, help="New directory, default: <data-root>/build/<video-mode>")
    parser.add_argument("--dataset-name", choices=(*DATASETS, "all"), default="ego4d")
    parser.add_argument("--task", choices=(*TASKS, "all"), default="STI")
    parser.add_argument("--splits", nargs="+", choices=("train", "test"), default=["train"])
    parser.add_argument("--past-length", type=int, help="Number of preceding utterances (default: 10)")
    parser.add_argument("--fore-length", type=int, help="Future utterances for supervision (default: 5, 0 disables forecasting)")
    parser.add_argument("--max-samples", type=int, help="Maximum valid examples per task, source and split")
    parser.add_argument("--exclude-ambiguous", action="store_true",
                        help="Skip multiple-target and partial-word masks without renumbering clips")
    parser.add_argument("--video-mode", choices=("metadata", "cut", "overlay"), default="metadata",
                        help="Write metadata only (default), cut raw MP4, or render annotated MP4")
    args = parser.parse_args(argv)
    if args.from_metadata and (args.past_length is not None or args.fore_length is not None or args.exclude_ambiguous):
        parser.error("Hub rows have fixed windows and labels. Omit --from-metadata to customize the build.")
    if args.save_keypoints and args.video_mode != "overlay":
        parser.error("--save-keypoints requires --video-mode overlay")
    if args.past_length is None:
        args.past_length = PAST_LENGTH
    if args.fore_length is None:
        args.fore_length = FORE_LENGTH
    args.data_root = args.data_root.resolve()
    if args.output_root is None:
        args.output_root = args.data_root / "build" / args.video_mode
    if args.past_length < 1 or args.fore_length < 0 or (args.max_samples is not None and args.max_samples < 1):
        parser.error("past-length and max-samples must be positive. fore-length must be nonnegative.")
    if len(args.splits) != len(set(args.splits)):
        parser.error("Choose each split only once.")
    return args


if __name__ == "__main__":
    try:
        build(parse_args())
    except (OSError, ImportError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Build failed: {exc}")
