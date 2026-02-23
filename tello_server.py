"""
Tello Drone Command Center - Backend Server
=============================================
This Flask server acts as a bridge between the web GUI and the Tello drone.
It handles:
  - Sending SDK commands via UDP
  - Receiving drone state/telemetry
  - Streaming the video feed as MJPEG
  - Executing automatic flight sequences

Requirements:
  pip install flask flask-cors opencv-python

Usage:
  1. Connect your PC to the Tello's Wi-Fi network (TELLO-XXXXXX)
  2. Run: python tello_server.py
  3. Open http://localhost:5000 in your browser
"""

import socket
import threading
import time
import json
import cv2
import struct
from flask import Flask, Response, jsonify, request, send_from_directory
from flask_cors import CORS

# ================================================================
#  TELLO DRONE CLASS
# ================================================================
class TelloDrone:
    """
    Low-level Tello SDK 2.0 interface over UDP.
    - Command port:   8889 (send commands, receive 'ok'/'error')
    - State port:     8890 (receive telemetry every ~100ms)
    - Video port:     11111 (receive H.264 video stream)
    """

    # Tello's IP and ports
    TELLO_IP = '192.168.10.1'
    CMD_PORT = 8889
    STATE_PORT = 8890
    VIDEO_PORT = 11111

    def __init__(self):
        self.connected = False
        self.streaming = False
        self.state = {}
        self.last_response = None
        self.response_event = threading.Event()

        # --- Command socket (send commands, receive responses) ---
        self.cmd_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.cmd_socket.bind(('', self.CMD_PORT))
        self.cmd_socket.settimeout(10)

        # --- State socket (receive telemetry) ---
        self.state_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.state_socket.bind(('', self.STATE_PORT))
        self.state_socket.settimeout(5)

        # --- Video capture ---
        self.video_cap = None
        self.current_frame = None
        self.frame_lock = threading.Lock()

        # --- Start background threads ---
        self._start_threads()

    def _start_threads(self):
        """Start background listener threads."""
        # Response listener
        t1 = threading.Thread(target=self._response_listener, daemon=True)
        t1.start()

        # State listener
        t2 = threading.Thread(target=self._state_listener, daemon=True)
        t2.start()

    def _response_listener(self):
        """Listen for command responses from the drone."""
        while True:
            try:
                data, _ = self.cmd_socket.recvfrom(1024)
                self.last_response = data.decode('utf-8').strip()
                self.response_event.set()
            except socket.timeout:
                continue
            except Exception as e:
                print(f"[Response Listener Error] {e}")
                continue

    def _state_listener(self):
        """Listen for telemetry state packets from the drone."""
        while True:
            try:
                data, _ = self.state_socket.recvfrom(1024)
                raw = data.decode('utf-8').strip()
                self._parse_state(raw)
            except socket.timeout:
                continue
            except Exception as e:
                print(f"[State Listener Error] {e}")
                continue

    def _parse_state(self, raw: str):
        """
        Parse Tello state string like:
        'pitch:0;roll:0;yaw:0;vgx:0;vgy:0;vgz:0;templ:60;temph:63;
         tof:10;h:0;bat:78;baro:405.49;time:0;agx:-9.00;agy:-4.00;agz:-997.00;'
        """
        try:
            pairs = raw.replace('\r', '').replace('\n', '').split(';')
            state = {}
            for pair in pairs:
                if ':' in pair:
                    key, val = pair.split(':', 1)
                    try:
                        state[key.strip()] = float(val.strip())
                    except ValueError:
                        state[key.strip()] = val.strip()
            self.state = state
        except Exception:
            pass

    def send_command(self, command: str, timeout: float = 10.0) -> str:
        """
        Send a command to the Tello and wait for a response.
        Returns the response string ('ok', 'error', or numeric value).
        """
        self.response_event.clear()
        self.last_response = None

        try:
            self.cmd_socket.sendto(
                command.encode('utf-8'),
                (self.TELLO_IP, self.CMD_PORT)
            )
            print(f"[CMD SENT] {command}")
        except Exception as e:
            return f"error: {e}"

        # Wait for response
        got_response = self.response_event.wait(timeout=timeout)
        if got_response and self.last_response:
            print(f"[CMD RESP] {self.last_response}")
            return self.last_response
        else:
            return "error: timeout"

    def connect(self) -> str:
        """Enter SDK mode - must be called first."""
        response = self.send_command('command')
        if response == 'ok':
            self.connected = True
        return response

    def start_video(self):
        """Start the video stream and begin capturing frames."""
        if self.streaming:
            return

        # Tell Tello to start streaming
        self.send_command('streamon')
        time.sleep(1)

        # Open the video stream with OpenCV
        # Tello streams H.264 over UDP on port 11111
        self.video_cap = cv2.VideoCapture(
            f'udp://@0.0.0.0:{self.VIDEO_PORT}',
            cv2.CAP_FFMPEG
        )
        # Alternative if above doesn't work:
        # self.video_cap = cv2.VideoCapture(f'udp://0.0.0.0:{self.VIDEO_PORT}')

        self.video_cap.set(cv2.CAP_PROP_BUFFERSIZE, 3)
        self.streaming = True

        # Start frame capture thread
        t = threading.Thread(target=self._video_capture_loop, daemon=True)
        t.start()

    def stop_video(self):
        """Stop the video stream."""
        self.streaming = False
        self.send_command('streamoff')
        if self.video_cap:
            self.video_cap.release()
            self.video_cap = None
        with self.frame_lock:
            self.current_frame = None

    def _video_capture_loop(self):
        """Continuously capture frames from the video stream."""
        while self.streaming and self.video_cap and self.video_cap.isOpened():
            ret, frame = self.video_cap.read()
            if ret:
                with self.frame_lock:
                    self.current_frame = frame
            else:
                time.sleep(0.01)

    def get_frame_jpeg(self) -> bytes:
        """Get the current frame as JPEG bytes."""
        with self.frame_lock:
            if self.current_frame is None:
                return None
            _, jpeg = cv2.imencode('.jpg', self.current_frame, [
                cv2.IMWRITE_JPEG_QUALITY, 70
            ])
            return jpeg.tobytes()

    def get_state(self) -> dict:
        """Return the current telemetry state."""
        return self.state.copy()

    def disconnect(self):
        """Clean up resources."""
        if self.streaming:
            self.stop_video()
        self.connected = False
        try:
            self.cmd_socket.close()
            self.state_socket.close()
        except:
            pass


# ================================================================
#  FLASK SERVER
# ================================================================
app = Flask(__name__, static_folder='.', static_url_path='')
CORS(app)

drone = TelloDrone()


# ---------- Serve the GUI ----------
@app.route('/')
def index():
    return send_from_directory('.', 'tello_control_live.html')


# ---------- Connect to drone ----------
@app.route('/api/connect', methods=['POST'])
def api_connect():
    """Enter SDK mode and establish connection."""
    response = drone.connect()
    return jsonify({
        'status': 'ok' if response == 'ok' else 'error',
        'response': response,
        'connected': drone.connected
    })


# ---------- Send any command ----------
@app.route('/api/command', methods=['POST'])
def api_command():
    """
    Send a command to the Tello.
    Body: { "command": "forward 50" }
    """
    data = request.get_json()
    cmd = data.get('command', '')

    if not cmd:
        return jsonify({'status': 'error', 'response': 'No command provided'}), 400

    if not drone.connected and cmd != 'command':
        return jsonify({'status': 'error', 'response': 'Not connected. Call /api/connect first.'}), 400

    response = drone.send_command(cmd)
    return jsonify({
        'status': 'ok' if 'error' not in response.lower() else 'error',
        'response': response,
        'command': cmd
    })


# ---------- Get telemetry state ----------
@app.route('/api/state', methods=['GET'])
def api_state():
    """Return the latest telemetry data."""
    state = drone.get_state()
    return jsonify({
        'connected': drone.connected,
        'streaming': drone.streaming,
        'state': state
    })


# ---------- Camera on/off ----------
@app.route('/api/camera/on', methods=['POST'])
def api_camera_on():
    """Start the video stream."""
    try:
        drone.start_video()
        return jsonify({'status': 'ok', 'streaming': True})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/camera/off', methods=['POST'])
def api_camera_off():
    """Stop the video stream."""
    drone.stop_video()
    return jsonify({'status': 'ok', 'streaming': False})


# ---------- MJPEG video stream ----------
@app.route('/api/video_feed')
def video_feed():
    """
    Serve the live video as an MJPEG stream.
    Use in <img src="/api/video_feed"> for real-time display.
    """
    def generate():
        while True:
            frame = drone.get_frame_jpeg()
            if frame:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            else:
                time.sleep(0.05)

    return Response(
        generate(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


# ---------- Execute a sequence ----------
@app.route('/api/sequence', methods=['POST'])
def api_sequence():
    """
    Execute a list of actions sequentially.
    Body: { "actions": [
        { "command": "takeoff" },
        { "command": "forward", "param": 100 },
        { "command": "cw", "param": 90 },
        { "command": "delay", "param": 3 },
        { "command": "land" }
    ]}
    """
    data = request.get_json()
    actions = data.get('actions', [])
    results = []

    for i, action in enumerate(actions):
        cmd = action.get('command', '')
        param = action.get('param')

        if cmd == 'delay':
            time.sleep(param or 1)
            results.append({'step': i + 1, 'command': f'delay {param}s', 'response': 'ok'})
            continue

        full_cmd = f"{cmd} {param}" if param else cmd
        response = drone.send_command(full_cmd)
        results.append({'step': i + 1, 'command': full_cmd, 'response': response})

        # Wait between commands for stability
        time.sleep(0.5)

    return jsonify({'status': 'ok', 'results': results})


# ---------- Battery check ----------
@app.route('/api/battery', methods=['GET'])
def api_battery():
    """Quick battery level check."""
    response = drone.send_command('battery?')
    return jsonify({'battery': response})


# ================================================================
#  MAIN
# ================================================================
if __name__ == '__main__':
    print("=" * 55)
    print("  TELLO DRONE COMMAND CENTER")
    print("=" * 55)
    print()
    print("  SETUP STEPS:")
    print("  1. Power on the Tello drone")
    print("  2. Connect PC Wi-Fi to TELLO-XXXXXX")
    print("  3. This server is starting on http://localhost:5000")
    print("  4. Click 'Connect' in the GUI to enter SDK mode")
    print()
    print("=" * 55)

    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
