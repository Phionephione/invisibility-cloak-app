from flask import Flask, render_template, request
from flask_socketio import SocketIO, emit
import cv2
import numpy as np
import base64

app = Flask(__name__)
# The secret key is needed for session management with SocketIO
app.config['SECRET_KEY'] = 'your-very-secret-key!' 
socketio = SocketIO(app)

# --- Global variables for state management ---
# We use a dictionary to store state for each unique user (session ID)
user_states = {}

def get_state():
    """Gets the state for the current user, creating it if it doesn't exist."""
    session_id = request.sid
    if session_id not in user_states:
        user_states[session_id] = {
            'background': None,
            'cloak_active': False,
            'color': 'red'
        }
    return user_states[session_id]

def base64_to_image(base64_string):
    """Decodes a Base64 string into an OpenCV image (NumPy array)."""
    # The string comes in the format 'data:image/jpeg;base64,....'
    # We need to remove the header part
    encoded_data = base64_string.split(',')[1]
    nparr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return img

def image_to_base64(img):
    """Encodes an OpenCV image (NumPy array) into a Base64 string."""
    _, buffer = cv2.imencode('.jpg', img)
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode('utf-8')

def get_color_bounds(color_name):
    # This function remains the same as before
    if color_name == 'red':
        lower1 = np.array([0, 120, 70]); upper1 = np.array([10, 255, 255])
        lower2 = np.array([170, 120, 70]); upper2 = np.array([180, 255, 255])
        return [(lower1, upper1), (lower2, upper2)]
    elif color_name == 'green':
        lower = np.array([40, 40, 40]); upper = np.array([80, 255, 255])
        return [(lower, upper)]
    elif color_name == 'blue':
        lower = np.array([100, 150, 0]); upper = np.array([140, 255, 255])
        return [(lower, upper)]
    return []

def process_frame(frame, state):
    """Applies the invisibility effect. Now takes the user's state as an argument."""
    if state['background'] is None:
        return frame

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    color_bounds = get_color_bounds(state['color'])
    if not color_bounds: return frame

    mask = cv2.inRange(hsv, color_bounds[0][0], color_bounds[0][1])
    if len(color_bounds) > 1:
        mask2 = cv2.inRange(hsv, color_bounds[1][0], color_bounds[1][1])
        mask += mask2
    
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, np.ones((3, 3), np.uint8), iterations=1)
    
    mask_inv = cv2.bitwise_not(mask)
    res1 = cv2.bitwise_and(frame, frame, mask=mask_inv)
    res2 = cv2.bitwise_and(state['background'], state['background'], mask=mask)
    
    return cv2.addWeighted(res1, 1, res2, 1, 0)

# --- Standard Flask Routes to Serve Pages ---
@app.route('/')
def index():
    return render_template('start.html')

@app.route('/cloak')
def cloak_page():
    return render_template('cloak.html')

# --- SocketIO Event Handlers for Real-Time Communication ---
@socketio.on('connect')
def handle_connect():
    """A new user has connected."""
    print(f'Client connected: {request.sid}')
    get_state() # Initialize state for the new user

@socketio.on('disconnect')
def handle_disconnect():
    """A user has disconnected."""
    print(f'Client disconnected: {request.sid}')
    if request.sid in user_states:
        del user_states[request.sid] # Clean up their state

@socketio.on('set_color')
def handle_set_color(data):
    """User selected a color from the landing page."""
    state = get_state()
    state['color'] = data.get('color', 'red')

@socketio.on('capture_background')
def handle_capture_background(data):
    """User wants to capture the background."""
    state = get_state()
    frame = base64_to_image(data)
    state['background'] = frame
    emit('status_update', {'message': 'Scenery captured! You may now activate the cloak.'})

@socketio.on('toggle_cloak')
def handle_toggle_cloak():
    """User toggled the cloak effect."""
    state = get_state()
    state['cloak_active'] = not state['cloak_active']

@socketio.on('image')
def handle_image(data):
    """This is the main processing loop. Receives an image, processes it, and sends it back."""
    state = get_state()
    frame = base64_to_image(data)
    
    processed_frame = frame
    if state['cloak_active']:
        processed_frame = process_frame(frame, state)
        
    # Send the processed image back to the same client
    emit('response_back', image_to_base64(processed_frame))

if __name__ == '__main__':
    # Use socketio.run() instead of app.run() for local testing
    socketio.run(app, debug=True)