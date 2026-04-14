import argparse
import json
import socket


def build_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Simple UDP debug receiver")
	parser.add_argument("--host", default="127.0.0.1", help="Host to bind")
	parser.add_argument("--port", type=int, default=5052, help="Port to bind")
	parser.add_argument(
		"--buffer-size", type=int, default=65535, help="Maximum UDP datagram size"
	)
	return parser.parse_args()


def main() -> None:
	args = build_args()
	sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
	sock.bind((args.host, args.port))

	print(f"Listening for UDP packets on {args.host}:{args.port}")
	print("Press Ctrl+C to stop.")

	try:
		while True:
			data, addr = sock.recvfrom(args.buffer_size)
			text = data.decode("utf-8", errors="replace")

			try:
				parsed = json.loads(text)
				packet_type = parsed.get("type", "unknown")
				visible = parsed.get("visible")
				landmarks = parsed.get("landmarks", [])
				swing = parsed.get("swing_test")
				print(
					f"[{addr[0]}:{addr[1]}] type={packet_type} "
					f"visible={visible} landmarks={len(landmarks)}"
				)
				if swing:
					print(
						f"  swing_test hand={swing.get('hand')} "
						f"peak_velocity={swing.get('peak_velocity')} {swing.get('unit')} "
						f"duration={swing.get('duration')}s"
					)
			except json.JSONDecodeError:
				print(f"[{addr[0]}:{addr[1]}] {text}")
	except KeyboardInterrupt:
		print("Stopping debug listener.")
	finally:
		sock.close()


if __name__ == "__main__":
	main()
