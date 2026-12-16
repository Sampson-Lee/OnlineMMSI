"""Render Online-MMSI player labels, boxes and upper-body keypoints at 5 fps.

Use build_online_mmsi.py --video-mode overlay to run this renderer.
"""
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from moviepy import VideoFileClip
from PIL import Image, ImageDraw, ImageFont

PLAYER_COLORS = ("red", "blue", "green", "yellow", "purple", "orange")
UPPER_BODY_KEYPOINT_INDICES = (0, 1, 2, 5, 6, 7, 8, 9, 10)
MAX_PLAYERS = len(PLAYER_COLORS)


class PlayerAnnotations:
    """Load a single game on demand. The underlying .npy files must be trusted."""

    def __init__(self, keypoint_dir, width=640, height=360):
        self.keypoint_dir = Path(keypoint_dir)
        self.keypoint_width = width
        self.keypoint_height = height
        with (self.keypoint_dir / "reference_timestamps.json").open(encoding="utf-8") as f:
            self.reference_timestamps = json.load(f)

    def load(self, file_name, player_num):
        data = np.load(self.keypoint_dir / f"{file_name}.npy", allow_pickle=True)
        ref = data[int(self.reference_timestamps[file_name])]
        rectangles = self.correct_rectangle_sequence(data, player_num, self.get_reference_rectangles(ref, player_num))
        points = self.correct_keypoint_sequence(data, player_num, self.get_reference_keypoints(ref, player_num))
        return self.normalize_annotations(points, rectangles)

    @staticmethod
    def frame_detections(keypoint_data_i):
        if isinstance(keypoint_data_i, np.ndarray):
            keypoint_data_i = keypoint_data_i.tolist()
        return keypoint_data_i or []

    def get_reference_keypoints(self, keypoint_data_ref, player_num):
        keypoint_seq_ref = np.zeros((MAX_PLAYERS, 17 * 2), dtype=np.float32)
        for keypoint_ref in self.frame_detections(keypoint_data_ref):
            player_idx = int(keypoint_ref["idx"])
            if 0 <= player_idx < min(player_num, MAX_PLAYERS):
                keypoint_wo_conf = np.delete(keypoint_ref["keypoints"], np.arange(2, len(keypoint_ref["keypoints"]), 3))
                keypoint_seq_ref[player_idx, :] = keypoint_wo_conf[: 17 * 2]
        return keypoint_seq_ref

    def get_reference_rectangles(self, keypoint_data_ref, player_num):
        rectangle_seq_ref = np.zeros((MAX_PLAYERS, 4), dtype=np.float32)
        for keypoint_ref in self.frame_detections(keypoint_data_ref):
            player_idx = int(keypoint_ref["idx"])
            if 0 <= player_idx < min(player_num, MAX_PLAYERS):
                rectangle = np.asarray(keypoint_ref["box"], dtype=int)
                rectangle_seq_ref[player_idx, :2] = rectangle[:2]
                rectangle_seq_ref[player_idx, 2:] = rectangle[:2] + rectangle[2:]
        return rectangle_seq_ref

    def correct_keypoint_sequence(self, keypoint_data, player_num, keypoint_seq_ref):
        keypoint_seq = np.zeros((MAX_PLAYERS, len(keypoint_data), 17 * 2), dtype=np.float32)

        for frame_idx, keypoint_data_i in enumerate(keypoint_data):
            for keypoint in self.frame_detections(keypoint_data_i):
                player_idx = int(keypoint["idx"])
                if 0 <= player_idx < min(player_num, MAX_PLAYERS):
                    keypoint_wo_conf = np.delete(keypoint["keypoints"], np.arange(2, len(keypoint["keypoints"]), 3))
                    # For duplicate ids, the
                    # later detection in the same frame overwrites the earlier.
                    keypoint_seq[player_idx, frame_idx, :] = keypoint_wo_conf[: 17 * 2]

            for player_idx in range(min(player_num, MAX_PLAYERS)):
                if np.sum(keypoint_seq[player_idx, frame_idx, :]) == 0:
                    keypoint_seq[player_idx, frame_idx, :] = keypoint_seq_ref[player_idx]

        return keypoint_seq

    def correct_rectangle_sequence(self, keypoint_data, player_num, rectangle_seq_ref):
        rectangle_seq = np.zeros((MAX_PLAYERS, len(keypoint_data), 4), dtype=np.float32)

        for frame_idx, keypoint_data_i in enumerate(keypoint_data):
            for keypoint in self.frame_detections(keypoint_data_i):
                player_idx = int(keypoint["idx"])
                if 0 <= player_idx < min(player_num, MAX_PLAYERS):
                    rectangle = np.asarray(keypoint["box"], dtype=int)
                    rectangle = np.clip(rectangle, 1, None)
                    rectangle_seq[player_idx, frame_idx, :2] = rectangle[:2]
                    rectangle_seq[player_idx, frame_idx, 2:] = rectangle[:2] + rectangle[2:]

            for player_idx in range(min(player_num, MAX_PLAYERS)):
                if np.sum(rectangle_seq[player_idx, frame_idx, :]) == 0:
                    rectangle_seq[player_idx, frame_idx, :] = rectangle_seq_ref[player_idx]

        return rectangle_seq

    def normalize_annotations(self, keypoint_seq, rectangle_seq):
        frame_count = keypoint_seq.shape[1]
        keypoint_seq = keypoint_seq.reshape(MAX_PLAYERS, frame_count, 17, 2)
        keypoint_seq = keypoint_seq.copy()
        rectangle_seq = rectangle_seq.copy()

        keypoint_seq[..., 0] /= float(self.keypoint_width)
        keypoint_seq[..., 1] /= float(self.keypoint_height)
        rectangle_seq[..., (0, 2)] /= float(self.keypoint_width)
        rectangle_seq[..., (1, 3)] /= float(self.keypoint_height)
        np.clip(keypoint_seq, 0.0, 1.0, out=keypoint_seq)
        np.clip(rectangle_seq, 0.0, 1.0, out=rectangle_seq)
        return keypoint_seq, rectangle_seq


@lru_cache(maxsize=None)
def load_player_font(size):
    for font_name in ("Arial.ttf", "DejaVuSans-Bold.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(font_name, size)
        except OSError:
            continue
    return ImageFont.load_default()


class VideoProcessor:
    """Draw each player with the color specified in the instruction."""

    def draw_text_rect_point_on_frame(self, frame, rectangle, keypoint):
        """Draw normalized annotations at the frame's actual resolution."""
        image = Image.fromarray(frame)
        frame_width, frame_height = image.size
        draw = ImageDraw.Draw(image)

        visual_scale = max(frame_height / 360.0, 0.5)
        line_width = max(2, round(5 * visual_scale))
        point_radius = max(2, round(3 * visual_scale))
        stroke_width = max(1, round(2 * visual_scale))
        font = load_player_font(max(10, round(20 * visual_scale)))

        for player_idx, (player_rectangle, player_keypoints) in enumerate(zip(rectangle, keypoint)):
            color = PLAYER_COLORS[player_idx]
            x1_norm, y1_norm, x2_norm, y2_norm = (float(value) for value in player_rectangle)
            if x2_norm > x1_norm and y2_norm > y1_norm:
                x1 = x1_norm * frame_width
                y1 = y1_norm * frame_height
                x2 = x2_norm * frame_width
                y2 = y2_norm * frame_height
                draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)
                draw.text((min(frame_width, max(0, int((x1 + x2) / 2))), min(frame_height, max(0, int((y1 + y2) / 2)))), f"Player{player_idx}", fill=color, font=font, stroke_width=stroke_width, stroke_fill="black", anchor="mm")

            for point_x_norm, point_y_norm in player_keypoints:
                if point_x_norm != 0 or point_y_norm != 0:
                    point_x = float(point_x_norm) * frame_width
                    point_y = float(point_y_norm) * frame_height
                    draw.ellipse((int(point_x) - point_radius, int(point_y) - point_radius, int(point_x) + point_radius, int(point_y) + point_radius), fill=color)

        return np.asarray(image)

    def process_video(self, video_clip, rectangles, keypoints, output_clip, fps=5, **write_options):
        """Render an already-cut clip with its already-cut annotations."""
        render_clip = video_clip.with_fps(fps)

        def annotate(get_frame, local_time):
            frame_idx = min(math.floor(float(local_time) * fps), keypoints.shape[1] - 1, rectangles.shape[1] - 1)
            return self.draw_text_rect_point_on_frame(get_frame(local_time), rectangles[:, frame_idx], keypoints[:, frame_idx])

        annotated_clip = render_clip.transform(annotate)
        try:
            annotated_clip.write_videofile(str(output_clip), fps=fps, codec="libx264", **write_options)
        finally:
            annotated_clip.close()
            render_clip.close()


def slice_keypoint_sequence(keypoint_seq, rectangle_seq, start_time, end_time, fps):
    """Slice normalized full-video annotations using [start_time, end_time)."""
    start_frame = max(0, math.floor(float(start_time) * fps))
    end_frame = math.ceil(float(end_time) * fps)
    end_frame = min(end_frame, keypoint_seq.shape[1], rectangle_seq.shape[1])
    if end_frame <= start_frame:
        raise ValueError(f"No keypoint frames in [{start_time}, {end_time}); available={keypoint_seq.shape[1]}")
    return keypoint_seq[:, start_frame:end_frame].copy(), rectangle_seq[:, start_frame:end_frame].copy()


class Overlay:
    """Render at 5 fps and retain only the current game in memory."""
    def __init__(self, args):
        self.reader = PlayerAnnotations(args.data_root / "keypoints" / f"keypoints_{args.dataset_name}")
        self.renderer = VideoProcessor()
        self.name = None
        self.save_keypoints = args.save_keypoints

    def render(self, name, count, source, start, end, dest):
        if name != self.name:
            self.points, self.boxes = self.reader.load(name, count)
            self.name = name
        points, boxes = slice_keypoint_sequence(self.points, self.boxes, start, end, 5)
        upper = points[:, :, UPPER_BODY_KEYPOINT_INDICES, :]
        if self.save_keypoints:
            np.savez_compressed(dest.with_suffix(".npz"), keypoints=points, upper_keypoints=upper, bboxes=boxes)
        with VideoFileClip(str(source)) as video:
            with video.subclipped(start, min(end, video.duration)) as clip:
                self.renderer.process_video(
                    clip, boxes, upper, dest,
                    audio_codec="aac", temp_audiofile=str(dest.with_suffix(".m4a")), logger=None,
                )
