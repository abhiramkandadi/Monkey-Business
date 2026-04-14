import argparse
import json
import socket
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp


LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_WRIST = 15
RIGHT_WRIST = 16


@dataclass
class SwingResult:
	hand: str
	peak_velocity: float
	unit: str
	duration: float


class HandSwingVelocityTester:
	def __init__(self, hold_seconds: float = 3.0) -> None:
		self.hold_seconds = hold_seconds
		self.state = "idle"
		self.active_hand: Optional[str] = None
		self.hold_started_at: Optional[float] = None
		self.hold_anchor: Optional[tuple] = None
		self.last_pos: Optional[tuple] = None
		self.last_ts: Optional[float] = None
		self.last_motion_ts: Optional[float] = None
		self.swing_started_at: Optional[float] = None
		self.peak_velocity = 0.0
		self.unit = "m/s"

	def _reset(self) -> None:
		self.state = "idle"
		self.active_hand = None
		self.hold_started_at = None
		self.hold_anchor = None
		self.last_pos = None
		self.last_ts = None
		self.last_motion_ts = None
		self.swing_started_at = None
		self.peak_velocity = 0.0

	def _distance3(self, a: tuple, b: tuple) -> float:
		dx = a[0] - b[0]
		dy = a[1] - b[1]
		dz = a[2] - b[2]
		return (dx * dx + dy * dy + dz * dz) ** 0.5

	def _is_raised(self, norm_landmarks: list, hand: str) -> bool:
		if hand == "left":
			wrist = norm_landmarks[LEFT_WRIST]
			shoulder = norm_landmarks[LEFT_SHOULDER]
		else:
			wrist = norm_landmarks[RIGHT_WRIST]
			shoulder = norm_landmarks[RIGHT_SHOULDER]
		return wrist.y < shoulder.y - 0.05

	def _position(self, norm_landmarks: list, world_landmarks: Optional[list], hand: str) -> tuple:
		if hand == "left":
			idx = LEFT_WRIST
		else:
			idx = RIGHT_WRIST

		if world_landmarks:
			w = world_landmarks[idx]
			self.unit = "m/s"
			return (w.x, w.y, w.z)

		n = norm_landmarks[idx]
		self.unit = "norm/s"
		return (n.x, n.y, n.z)

	def _select_hand(self, norm_landmarks: list) -> Optional[str]:
		left_up = self._is_raised(norm_landmarks, "left")
		right_up = self._is_raised(norm_landmarks, "right")
		if left_up and right_up:
			left_wrist_y = norm_landmarks[LEFT_WRIST].y
			right_wrist_y = norm_landmarks[RIGHT_WRIST].y
			return "left" if left_wrist_y < right_wrist_y else "right"
		if left_up:
			return "left"
		if right_up:
			return "right"
		return None

	def update(self, result, now: float) -> Optional[SwingResult]:
		norm = result.pose_landmarks.landmark if result.pose_landmarks else None
		world = result.pose_world_landmarks.landmark if result.pose_world_landmarks else None
		if not norm:
			self._reset()
			return None

		hand = self.active_hand if self.active_hand else self._select_hand(norm)
		if hand is None:
			self._reset()
			return None

		if not self._is_raised(norm, hand) and self.state in {"idle", "holding", "armed"}:
			self._reset()
			return None

		pos = self._position(norm, world, hand)

		if self.state == "idle":
			self.state = "holding"
			self.active_hand = hand
			self.hold_started_at = now
			self.hold_anchor = pos
			self.last_pos = pos
			self.last_ts = now
			return None

		if self.state == "holding":
			assert self.hold_started_at is not None
			assert self.hold_anchor is not None
			if self._distance3(pos, self.hold_anchor) > 0.08:
				# Hand moved too much while trying to hold still; restart hold timer.
				self.hold_started_at = now
				self.hold_anchor = pos
				self.last_pos = pos
				self.last_ts = now
				return None

			if now - self.hold_started_at >= self.hold_seconds:
				self.state = "armed"
				self.last_pos = pos
				self.last_ts = now
				print(f"[{hand}] Hold detected for {self.hold_seconds:.1f}s. Swing now.")
			return None

		if self.state == "armed":
			assert self.last_pos is not None
			assert self.last_ts is not None
			dt = max(1e-6, now - self.last_ts)
			speed = self._distance3(pos, self.last_pos) / dt
			self.last_pos = pos
			self.last_ts = now
			if speed > 0.75:
				self.state = "swinging"
				self.swing_started_at = now
				self.last_motion_ts = now
				self.peak_velocity = speed
				print(f"[{hand}] Swing start. Current speed: {speed:.3f} {self.unit}")
			return None

		if self.state == "swinging":
			assert self.last_pos is not None
			assert self.last_ts is not None
			assert self.swing_started_at is not None
			dt = max(1e-6, now - self.last_ts)
			speed = self._distance3(pos, self.last_pos) / dt
			self.last_pos = pos
			self.last_ts = now
			if speed > self.peak_velocity:
				self.peak_velocity = speed
			if speed > 0.35:
				self.last_motion_ts = now

			if self.last_motion_ts is not None and (now - self.last_motion_ts) > 0.35:
				duration = now - self.swing_started_at
				out = SwingResult(
					hand=hand,
					peak_velocity=self.peak_velocity,
					unit=self.unit,
					duration=duration,
				)
				print(
					f"[{hand}] Swing done. Peak velocity: {self.peak_velocity:.3f} {self.unit} "
					f"over {duration:.2f}s"
				)
				self._reset()
				return out

		return None

	def status_text(self) -> str:
		if self.state == "holding" and self.hold_started_at is not None:
			return (
				f"State: holding {self.active_hand} "
				f"({time.time() - self.hold_started_at:.1f}/{self.hold_seconds:.1f}s)"
			)
		if self.state == "armed":
			return f"State: armed ({self.active_hand}) - swing now"
		if self.state == "swinging":
			return f"State: swinging ({self.active_hand}) peak={self.peak_velocity:.3f} {self.unit}"
		return "State: idle - raise one hand above shoulder"


def build_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="MediaPipe pose tracker with UDP output")
	parser.add_argument("--host", default="127.0.0.1", help="UDP destination host")
	parser.add_argument("--port", type=int, default=5052, help="UDP destination port")
	parser.add_argument(
		"--camera",
		type=int,
		default=1,
		help="Raw camera index for OpenCV (0-based)",
	)
	parser.add_argument(
		"--camera-number",
		type=int,
		default=None,
		help="Human camera number (1-based). Example: --camera-number 2 maps to index 1.",
	)
	parser.add_argument(
		"--backend",
		choices=["msmf", "dshow"],
		default="msmf",
		help="Video capture backend. Use msmf or dshow.",
	)
	parser.add_argument(
		"--allow-fallback",
		action="store_true",
		help="Allow trying other indices if requested camera fails.",
	)
	parser.add_argument(
		"--min-detection-confidence",
		type=float,
		default=0.5,
		help="Minimum confidence for pose detection",
	)
	parser.add_argument(
		"--min-tracking-confidence",
		type=float,
		default=0.5,
		help="Minimum confidence for landmark tracking",
	)
	parser.add_argument(
		"--no-preview",
		action="store_true",
		help="Disable OpenCV preview window",
	)
	return parser.parse_args()


def extract_landmarks(result) -> dict:
	pose_landmarks = result.pose_landmarks
	if pose_landmarks is None:
		return {"visible": False, "landmarks": []}

	landmarks = []
	for idx, lm in enumerate(pose_landmarks.landmark):
		landmarks.append(
			{
				"id": idx,
				"x": round(lm.x, 6),
				"y": round(lm.y, 6),
				"z": round(lm.z, 6),
				"visibility": round(lm.visibility, 6),
			}
		)

	return {"visible": True, "landmarks": landmarks}


def open_camera_with_fallback(preferred_index: int, backend_flag: int, allow_fallback: bool) -> tuple:
	if allow_fallback:
		indices = [preferred_index, 1, 0, 2, 3]
	else:
		indices = [preferred_index]

	seen = set()
	ordered_indices = []
	for idx in indices:
		if idx not in seen:
			ordered_indices.append(idx)
			seen.add(idx)

	for idx in ordered_indices:
		cap = cv2.VideoCapture(idx, backend_flag)
		if not cap.isOpened():
			cap.release()
			continue

		ok, _ = cap.read()
		if ok:
			return cap, idx

		cap.release()

	raise RuntimeError(
		f"Unable to open a usable camera. Tried indices: {ordered_indices}. "
		"Check camera permissions and whether another app is locking the webcam."
	)


def main() -> None:
	args = build_args()
	udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
	target = (args.host, args.port)
	tester = HandSwingVelocityTester(hold_seconds=3.0)
	backend_flag = cv2.CAP_MSMF if args.backend == "msmf" else cv2.CAP_DSHOW

	if args.camera_number is not None:
		if args.camera_number < 1:
			raise ValueError("--camera-number must be >= 1")
		requested_index = args.camera_number - 1
	else:
		requested_index = args.camera

	cap, selected_camera = open_camera_with_fallback(
		requested_index,
		backend_flag,
		allow_fallback=args.allow_fallback,
	)

	mp_pose = mp.solutions.pose
	mp_draw = mp.solutions.drawing_utils

	with mp_pose.Pose(
		min_detection_confidence=args.min_detection_confidence,
		min_tracking_confidence=args.min_tracking_confidence,
	) as pose:
		print(f"Backend: {args.backend}")
		print(f"Requested camera index: {requested_index}")
		print(f"Using camera index {selected_camera}")
		print(f"Streaming UDP pose data to {args.host}:{args.port}")
		print("Press 'q' to quit.")

		while True:
			ok, frame = cap.read()
			if not ok:
				print("Failed to read frame from camera; stopping tracker.")
				break

			rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
			result = pose.process(rgb)
			now = time.time()
			swing_result = tester.update(result, now)

			payload = {
				"type": "pose",
				"timestamp": now,
				**extract_landmarks(result),
			}
			if swing_result is not None:
				payload["swing_test"] = {
					"hand": swing_result.hand,
					"peak_velocity": round(swing_result.peak_velocity, 6),
					"unit": swing_result.unit,
					"duration": round(swing_result.duration, 6),
				}

			message = json.dumps(payload, separators=(",", ":")).encode("utf-8")
			udp_socket.sendto(message, target)

			if not args.no_preview:
				if result.pose_landmarks:
					mp_draw.draw_landmarks(
						frame,
						result.pose_landmarks,
						mp_pose.POSE_CONNECTIONS,
					)

				cv2.putText(
					frame,
					tester.status_text(),
					(10, 30),
					cv2.FONT_HERSHEY_SIMPLEX,
					0.6,
					(0, 255, 0),
					2,
					cv2.LINE_AA,
				)

				cv2.imshow("MediaPipe Tracker", frame)
				if cv2.waitKey(1) & 0xFF == ord("q"):
					break

	cap.release()
	udp_socket.close()
	cv2.destroyAllWindows()


if __name__ == "__main__":
	main()
