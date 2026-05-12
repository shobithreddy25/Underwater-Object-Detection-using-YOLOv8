from flask import Flask, render_template, request, redirect, url_for, session, send_file
import os
import time
import cv2
import numpy as np
from werkzeug.utils import secure_filename
from ultralytics import YOLO 
from fpdf import FPDF
from io import BytesIO

# Initialize Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your_secret_key'  
app.config['UPLOAD_FOLDER'] = 'static/uploads/'
app.config['DETECTED_FOLDER'] = 'static/detected/'

# Create upload directories if they don't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['DETECTED_FOLDER'], exist_ok=True)

# Configure allowed extensions for image uploads
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Load the trained YOLOv8 model
model = YOLO('best.pt')  # Update this path to your model location

def detect_objects(img_path, output_path):
    # Run inference on the image
    results = model(img_path)
    
    # Save the result with bounding boxes
    for r in results:
        im_with_boxes = r.plot()  # This plots the detection results on the image
        cv2.imwrite(output_path, im_with_boxes)
    
    # Extract detected classes and confidences
    detections = []
    names = model.names
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            detections.append({'class': names[cls_id], 'confidence': round(conf * 100, 2)})
            
    # Count occurrences for a cleaner summary
    summary = {}
    for items in detections:
        c = items['class']
        if c in summary:
            summary[c]['count'] += 1
            summary[c]['confidences'].append(items['confidence'])
        else:
            summary[c] = {'count': 1, 'confidences': [items['confidence']]}
            
    # Format the summary for display
    formatted_detections = []
    for cls, data in summary.items():
        avg_conf = sum(data['confidences']) / len(data['confidences'])
        formatted_detections.append({'class': cls, 'count': data['count'], 'avg_confidence': round(avg_conf, 2)})
    
    return output_path, formatted_detections

@app.route('/', methods=['GET', 'POST'])
def index():
    # Check if this is an initial page load
    if 'initial_load' not in session:
        session['initial_load'] = True
        session['history'] = []
        return render_template('index.html', history=[], uploaded=False)
    
    if 'history' not in session:
        session['history'] = []
        
    history = session.get('history', [])
    
    if request.method == 'POST':
        if 'image' not in request.files:
            return redirect(request.url)
        
        file = request.files['image']
        
        if file.filename == '':
            return redirect(request.url)
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            timestamp = int(time.time())
            unique_filename = f"{timestamp}_{filename}"
            
            img_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
            file.save(img_path)
            
            detected_filename = f"detected_{unique_filename}"
            detected_path = os.path.join(app.config['DETECTED_FOLDER'], detected_filename)
            
            # Get detections alongside generating the image
            _, detections = detect_objects(img_path, detected_path)
            
            # Store in history
            upload_data = {
                'timestamp': timestamp,
                'img_path': img_path,
                'detected_path': detected_path.replace('static/', ''), # removes local path formatting for template
                'detections': detections
            }
            
            # Insert at the beginning, limit to 5
            history.insert(0, upload_data)
            if len(history) > 5:
                history.pop()
                
            session['history'] = history
            
            return render_template('index.html', 
                                   uploaded=True, 
                                   current=upload_data,
                                   history=history)
    
    # For GET requests
    if history:
        # Show top item as current if we have history
        return render_template('index.html',
                               uploaded=True,
                               current=history[0],
                               history=history)
    
    return render_template('index.html', uploaded=False, history=[])

@app.route('/download_report/<int:timestamp>')
def download_report(timestamp):
    history = session.get('history', [])
    # Find the requested report
    target_data = next((item for item in history if item['timestamp'] == timestamp), None)
    
    if not target_data:
        return "Report not found", 404
        
    # Generate PDF
    pdf = FPDF()
    pdf.add_page()
    
    # Title
    pdf.set_font("Helvetica", 'B', 24) # FPDF2 uses Helvetica natively
    pdf.cell(0, 20, "DeepSea Vision - Detection Report", ln=True, align='C')
    pdf.ln(10)
    
    # Original Image
    pdf.set_font("Helvetica", 'B', 14)
    pdf.cell(0, 10, "Original Stream:", ln=True)
    try:
        pdf.image(target_data['img_path'], w=150)
    except Exception as e:
        pdf.cell(0, 10, f"Error loading image: {str(e)}", ln=True)
        
    pdf.ln(10)
        
    # Detected Image
    pdf.add_page()
    pdf.set_font("Helvetica", 'B', 14)
    pdf.cell(0, 10, "AI Detection Results:", ln=True)
    full_detected_path = f"static/{target_data['detected_path']}"
    try:
        pdf.image(full_detected_path, w=150)
    except Exception as e:
        pdf.cell(0, 10, f"Error loading image: {str(e)}", ln=True)
        
    pdf.ln(10)
    
    # Table of Detections
    pdf.set_font("Helvetica", 'B', 14)
    pdf.cell(0, 10, "Detected Marine Life / Objects:", ln=True)
    pdf.ln(5)
    
    # Table Header
    pdf.set_fill_color(200, 220, 255)
    pdf.set_font("Helvetica", 'B', 12)
    pdf.cell(70, 10, "Class Name", border=True, fill=True)
    pdf.cell(40, 10, "Count", border=True, align='C', fill=True)
    pdf.cell(60, 10, "Avg Confidence (%)", border=True, align='C', fill=True)
    pdf.ln()
    
    # Table Rows
    pdf.set_font("Helvetica", '', 12)
    for index, d in enumerate(target_data['detections']):
        fill = (index % 2 == 0) # alternate row colors
        if fill:
            pdf.set_fill_color(240, 245, 255)
        pdf.cell(70, 10, str(d['class']), border=True, fill=fill)
        pdf.cell(40, 10, str(d['count']), border=True, align='C', fill=fill)
        pdf.cell(60, 10, f"{d['avg_confidence']}%", border=True, align='C', fill=fill)
        pdf.ln()

    if not target_data['detections']:
        pdf.cell(170, 10, "No objects detected.", border=True, align='C')
        pdf.ln()
        
    # Save PDF to BytesIO and send file
    output_pdf = pdf.output()
    
    mem = BytesIO(output_pdf)
    mem.seek(0)
    
    return send_file(
        mem,
        download_name=f"DeepSea_Report_{timestamp}.pdf",
        as_attachment=True,
        mimetype='application/pdf'
    )

@app.route('/clear-session', methods=['GET'])
def clear_session():
    # Optional route to manually clear the session
    session.clear()
    return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(debug=True)