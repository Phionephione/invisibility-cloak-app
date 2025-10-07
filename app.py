from flask import Flask, render_template, Response, jsonify, request
import cv2
import numpy as np
import time

app = Flask(__name__)

# --- Global variables for state management ---
video_capture = None
background = None
cloak_active = False
selected_color = 'red'  # Default color

def get_camera():
    """Initializes and returns the camera object if not already active."""
    global video_capture
    if video_capture is None or not video_capture.isOpened():
        video_capture = cv2.VideoCapture(0)
        # Allow the camera a moment to warm up
        time.sleep(2.0)
    return video_capture

def release_camera():
    """Releases the camera resource, turning it off."""
    global video_capture
    if video_capture:
        video_capture.release()
        video_capture = None
        return True
    return False

def get_color_bounds(color_name):
    """Returns the lower and upper HSV bounds for a given color name."""
    if color_name == 'red':
        # Red has two ranges in the HSV space, so we check both
        lower1 = np.array([0, 120, 70])
        upper1 = np.array([10, 255, 255])
        lower2 = np.array([170, 120, 70])
        upper2 = np.array([180, 255, 255])
        return [(lower1, upper1), (lower2, upper2)]
    elif color_name == 'green':
        lower = np.array([40, 40, 40])
        upper = np.array([80, 255, 255])
        return [(lower, upper)]
    elif color_name == 'blue':
        lower = np.array([100, 150, 0])
        upper = np.array([140, 255, 255])
        return [(lower, upper)]
    return []

def process_frame(frame):
    """Applies the invisibility cloak effect for the selected color."""
    global background, selected_color
    if background is None:
        return frame

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    color_bounds = get_color_bounds(selected_color)
    if not color_bounds:
        return frame

    # Create a mask by combining the ranges for the selected color
    mask = cv2.inRange(hsv, color_bounds[0][0], color_bounds[0][1])
    # If the color (like red) has a second range, add it to the mask
    if len(color_bounds) > 1:
        mask2 = cv2.inRange(hsv, color_bounds[1][0], color_bounds[1][1])
        mask = mask + mask2
    
    # Refine the mask to remove small noises
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, np.ones((3, 3), np.uint8), iterations=1)
    
    # Create an inverted mask to select the parts of the image that are NOT the cloak color
    mask_inv = cv2.bitwise_not(mask)

    # Segment out the non-cloak parts of the current frame
    res1 = cv2.bitwise_and(frame, frame, mask=mask_inv)
    # Get the part of the background that corresponds to the cloak's position
    res2 = cv2.bitwise_and(background, background, mask=mask)
    
    # Combine the two parts to create the final illusion
    return cv2.addWeighted(res1, 1, res2, 1, 0)

def generate_frames():
    """A generator function that yields video frames to be streamed."""
    while True:
        cam = get_camera()
        if not cam or not cam.isOpened():
            # If camera was released, stop the generator
            break
            
        success, frame = cam.read()
        if not success:
            break
        else:
            if cloak_active:
                frame = process_frame(frame)
            
            # Encode the frame as JPEG
            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            
            # Yield the frame in the multipart response format
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# --- Page Routes ---
@app.route('/')
def index():
    """Serves the landing page where users select the cloak color."""
    global selected_color
    # Reset to default color every time the user visits the home page for a clean start
    selected_color = 'red' 
    release_camera() # Ensure camera is off
    return render_template('start.html')

@app.route('/cloak')
def cloak_page():
    """Serves the main application page."""
    return render_template('cloak.html')

# --- API and Video Routes ---
@app.route('/video_feed')
def video_feed():
    """The video streaming route that the `<img>` tag in the HTML points to."""
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/stop_camera', methods=['POST'])
def stop_camera_route():
    """API endpoint to stop the camera feed."""
    if release_camera():
        return jsonify({'status': 'success', 'message': 'Camera stopped.'})
    return jsonify({'status': 'error', 'message': 'Camera was not active.'})

@app.route('/set_color', methods=['POST'])
def set_color_route():
    """API endpoint to set the cloak color from the frontend."""
    global selected_color
    data = request.get_json()
    color = data.get('color')
    if color in ['red', 'green', 'blue']:
        selected_color = color
        return jsonify({'status': 'success', 'message': f'Cloak color set to {color}.'})
    return jsonify({'status': 'error', 'message': 'Invalid color specified.'})

@app.route('/capture_background', methods=['POST'])
def capture_background_route():
    """API endpoint to capture the background frame."""
    global background
    cam = get_camera()
    success, frame = cam.read()
    if success:
        background = frame
        return jsonify({'status': 'success', 'message': 'Background captured!'})
    return jsonify({'status': 'error', 'message': 'Could not capture background.'})

@app.route('/toggle_cloak', methods=['POST'])
def toggle_cloak_route():
    """API endpoint to toggle the cloak effect on or off."""
    global cloak_active
    cloak_active = not cloak_active
    return jsonify({'status': 'success', 'cloak_active': cloak_active})

if __name__ == '__main__':
    # The app is run with debug=True for development. 
    # For a real deployment, a production web server like Gunicorn should be used.
    app.run(debug=True)