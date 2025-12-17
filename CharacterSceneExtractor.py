#!/usr/bin/env python3
import sys
import os
import argparse
import cv2
import face_recognition
import numpy as np
from datetime import timedelta
from tqdm import tqdm
from moviepy.editor import VideoFileClip, concatenate_videoclips

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="CharacterSceneExtractor: Detect a specific face in a video and output a timecode report."
    )
    parser.add_argument(
        "--video_path",
        required=True,
        help="Path to the source video file (e.g., input.mp4)"
    )
    parser.add_argument(
        "--sample_dir",
        required=True,
        help="Path to a directory containing 2-5 clear reference images of the target character"
    )
    parser.add_argument(
        "--output_file",
        required=True,
        help="Path to save the final timecode report text file (e.g., report.txt)"
    )
    return parser.parse_args()

def load_reference_embeddings(sample_dir):
    """
    Load images from sample_dir and generate a single average known face embedding.
    """
    known_embeddings = []
    
    if not os.path.isdir(sample_dir):
        print(f"Error: Sample directory '{sample_dir}' not found.")
        sys.exit(1)

    print(f"Loading reference images from: {sample_dir}")
    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    
    for filename in os.listdir(sample_dir):
        ext = os.path.splitext(filename)[1].lower()
        if ext not in valid_extensions:
            continue
            
        params_path = os.path.join(sample_dir, filename)
        # Load image
        image = face_recognition.load_image_file(params_path)
        # Detect faces
        boxes = face_recognition.face_locations(image)
        
        if len(boxes) != 1:
            print(f"Warning: Skipped '{filename}'. Expected exactly 1 face, found {len(boxes)}.")
            continue
            
        # success, compute encoding
        encoding = face_recognition.face_encodings(image, boxes)[0]
        known_embeddings.append(encoding)

    if not known_embeddings:
        print("Error: No valid reference face embeddings could be generated from the sample directory.")
        sys.exit(1)
        
    # Average the embeddings to get a robust representation
    avg_embedding = np.mean(known_embeddings, axis=0)
    print(f"Successfully generated reference embedding from {len(known_embeddings)} images.")
    return avg_embedding

def frame_to_timecode(frame_num, fps):
    """Convert frame number to HH:MM:SS.mmm string format."""
    total_seconds = frame_num / fps
    td = timedelta(seconds=total_seconds)
    # timedelta string is usually [D days, ]H:MM:SS.micros
    # We want to format it nicely.
    
    total_ms = int(total_seconds * 1000)
    ms = total_ms % 1000
    seconds = (total_ms // 1000) % 60
    minutes = (total_ms // (1000 * 60)) % 60
    hours = (total_ms // (1000 * 60 * 60))
    
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{ms:03d}"

def analyze_video(video_path, target_embedding, tolerance=0.6, batch_size=1):
    """
    Scan video frame by frame, detecting faces and comparing with target.
    Returns a list of frame indices where the character was detected.
    """
    if not os.path.isfile(video_path):
        print(f"Error: Video file '{video_path}' not found.")
        sys.exit(1)

    video_capture = cv2.VideoCapture(video_path)
    if not video_capture.isOpened():
        print("Error: Could not open video file.")
        sys.exit(1)
        
    total_frames = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = video_capture.get(cv2.CAP_PROP_FPS)
    
    if fps <= 0:
        print("Warning: FPS detection failed or is 0, defaulting to 24.")
        fps = 24.0

    print(f"Processing video: {video_path} ({total_frames} frames, {fps:.2f} FPS)")
    
    detected_frames = []
    
    # We use tqdm for a progress bar
    pbar = tqdm(total=total_frames, unit="frames")
    
    frame_idx = 0
    while True:
        ret, frame = video_capture.read()
        if not ret:
            break
            
        # Optimization: Resize frame to 1/4 size for faster face recognition processing
        # This drastically speeds up detection at cost of detecting very small faces
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        
        # specific to face_recognition: convert BGR (OpenCV) to RGB (face_recognition)
        # dlib requires contiguous arrays, slicing [::-1] makes it non-contiguous
        rgb_small_frame = np.ascontiguousarray(small_frame[:, :, ::-1])
        
        # Detect all faces in current frame of video
        face_locations = face_recognition.face_locations(rgb_small_frame)
        
        if face_locations:
            face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
            
            # Check if any face matches the target
            matches = face_recognition.compare_faces(
                [target_embedding], 
                np.array(face_encodings),
                tolerance=tolerance
            )
            
            # matches is a list of lists if we passed multiple knowns? 
            # actually compare_faces broadcasts knowns (list) against unknown (single or list?),
            # wait, signature: compare_faces(known_face_encodings, face_encoding_to_check, tolerance=0.6)
            # if face_encoding_to_check is a list, it returns a list of matching results.
            # but here we are checking each detected face against our single known embedding.
            
            # face_recognition.compare_faces returns a list of True/False for each known face. 
            # We have 1 known face, so it returns [True] or [False] for each unknown face check.
            # Wait, implementation:
            # results = []
            # for unknown_face in unknown_faces:
            #    results.append(compare_faces([target], unknown_face))
            
            for encoding in face_encodings:
                # Compare this detected face against our target
                # returns list of booleans (one for each known face)
                match = face_recognition.compare_faces([target_embedding], encoding, tolerance=tolerance)
                if match[0]:
                    detected_frames.append(frame_idx)
                    break # specific character found in this frame, no need to check other faces in same frame

        pbar.update(1)
        frame_idx += 1

    video_capture.release()
    pbar.close()
    
    return detected_frames, fps, total_frames

def consolidate_segments(detected_frames, fps, continuity_threshold_seconds=1.0):
    """
    Group frame indices into continuous segments.
    continuity_threshold_seconds: max gap to still consider same segment.
    """
    if not detected_frames:
        return []

    segments = []
    
    # Max frame gap allowed to merge two detections into one segment
    max_gap_frames = int(continuity_threshold_seconds * fps)
    
    start_frame = detected_frames[0]
    last_frame = detected_frames[0]
    
    for i in range(1, len(detected_frames)):
        current_frame = detected_frames[i]
        
        if current_frame - last_frame <= max_gap_frames:
            # Continue segment
            last_frame = current_frame
        else:
            # End of current segment
            segments.append((start_frame, last_frame))
            start_frame = current_frame
            last_frame = current_frame
            
    # Append the last segment
    segments.append((start_frame, last_frame))
    
    return segments

def generate_report(segments, fps, video_name, output_file):
    """
    Write the segments to the output file.
    """
    print(f"Generating report to: {output_file}")
    
    try:
        with open(output_file, "w") as f:
            f.write(f"# [{video_name}] - Character Detection Report\n")
            
            if not segments:
                f.write("No appearances detected.\n")
                return

            for start_frame, end_frame in segments:
                start_time = frame_to_timecode(start_frame, fps)
                end_time = frame_to_timecode(end_frame, fps)
                
                # Duration
                duration_frames = end_frame - start_frame
                # For a single frame appearance, duration might be 0 in diff, 
                # but physically it's 1 frame time. Let's say duration is (end - start) + 1 frame roughly?
                # Or just simple difference. The prompt example: 
                # 00:00:15.123 - 00:00:28.456 (Duration: 13.333s)
                # It accepts simple diff.
                
                duration_seconds = (end_frame - start_frame) / fps
                # If single frame, let's at least give it 1/FPS duration or just 0 if strict math
                # Usually duration = end_timestamp - start_timestamp
                # If we detected frame X as start and frame X as end, duration is 0?
                # Let's stick to standard time diff.
                
                f.write(f"{start_time} - {end_time} (Duration: {duration_seconds:.3f}s)\n")
                
    
    except IOError as e:
        print(f"Error writing report: {e}")

def create_supercut(video_path, segments, fps, output_path):
    """
    Cut the video into segments and merge them into a single file.
    """
    if not segments:
        print("No segments to create supercut.")
        return False
        
    try:
        print(f"Creating supercut with {len(segments)} segments...")
        video = VideoFileClip(video_path)
        clips = []
        
        for start_frame, end_frame in segments:
            # Convert frame to seconds
            start_t = start_frame / fps
            end_t = end_frame / fps
            
            # Create subclip
            # Ensure we don't go out of bounds
            if end_t > video.duration:
                end_t = video.duration
            
            clip = video.subclip(start_t, end_t)
            clips.append(clip)
            
        if clips:
            final_clip = concatenate_videoclips(clips)
            final_clip.write_videofile(output_path, codec="libx264", audio_codec="aac")
            video.close()
            return True
            
    except Exception as e:
        print(f"Error creating supercut: {e}")
        return False

def main():
    args = parse_arguments()
    
    # 1. Load Reference
    target_embedding = load_reference_embeddings(args.sample_dir)
    
    # 2. Process Video
    detected_frames, fps, total_frames = analyze_video(args.video_path, target_embedding)
    
    # 3. Consolidate
    # Allow 1 second gap to handle dropped detections (face turns away briefly, blur, etc.)
    segments = consolidate_segments(detected_frames, fps, continuity_threshold_seconds=1.0)
    
    # 4. Report
    video_name = os.path.basename(args.video_path)
    generate_report(segments, fps, video_name, args.output_file)
    
    print("Done.")

if __name__ == "__main__":
    main()
