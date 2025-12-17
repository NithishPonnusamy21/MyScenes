import streamlit as st
import os
import tempfile
import cv2
import face_recognition
import numpy as np
from CharacterSceneExtractor import load_reference_embeddings, analyze_video, consolidate_segments, frame_to_timecode, create_supercut

# Set page configuration
st.set_page_config(
    page_title="Character Scene Extractor",
    page_icon="🎬",
    layout="wide"
)

def save_uploaded_file(uploaded_file, directory):
    try:
        if not os.path.exists(directory):
            os.makedirs(directory)
        file_path = os.path.join(directory, uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        return file_path
    except Exception as e:
        st.error(f"Error saving file: {e}")
        return None

def main():
    st.title("🎬 Character Scene Extractor")
    st.markdown("""
    Upload a video and reference images of a character to detect scenes where they appear.
    """)

    # Initialize session state
    if 'processing_complete' not in st.session_state:
        st.session_state.processing_complete = False
    if 'report_text' not in st.session_state:
        st.session_state.report_text = ""
    if 'supercut_path' not in st.session_state:
        st.session_state.supercut_path = None
    if 'segments' not in st.session_state:
        st.session_state.segments = []

    # Persistent workspace
    workspace = "workspace"
    os.makedirs(workspace, exist_ok=True)
    sample_dir = os.path.join(workspace, "samples")
    video_dir = os.path.join(workspace, "video")
    os.makedirs(sample_dir, exist_ok=True)
    os.makedirs(video_dir, exist_ok=True)

    # Sidebar for inputs
    with st.sidebar:
        st.header("1. Upload Inputs")
        
        st.subheader("Step A: The Person")
        st.caption("Upload 2-5 photos of the character you want to find.")
        uploaded_images = st.file_uploader(
            "Reference Images", 
            type=['jpg', 'jpeg', 'png'], 
            accept_multiple_files=True
        )
        
        st.subheader("Step B: The Video")
        st.caption("Upload the video file to search inside.")
        uploaded_video = st.file_uploader("Target Video", type=['mp4', 'mov', 'avi', 'mkv'])
        
        # Settings
        st.header("2. Settings")
        tolerance = st.slider("Face Match Tolerance", 0.3, 0.8, 0.6, 0.05, help="Lower value = stricter matching (fewer false positives). Higher value = looser matching.")
        continuity = st.slider("Segment Continuity (sec)", 0.5, 5.0, 1.0, 0.5, help="Max gap in seconds to merge scenes together.")
        generate_supercut = st.checkbox("Generate Supercut Video (Slow)", value=True, help="Create a single video file containing only the scenes where the character appears.")

        process_btn = st.button("Start Processing", type="primary", disabled=not (uploaded_images and uploaded_video))

    # Main Area: Input Video Preview
    if uploaded_video:
        st.subheader("Input Video Preview")
        st.video(uploaded_video)

    # Processing Logic
    if process_btn and uploaded_images and uploaded_video:
        # Clear previous state
        st.session_state.processing_complete = False
        st.session_state.report_text = ""
        st.session_state.supercut_path = None
        
        # --- Step 1: Process Reference Images ---
        st.info("Processing reference images...")
        saved_image_count = 0
        # Clean sample dir first
        for f in os.listdir(sample_dir):
            os.remove(os.path.join(sample_dir, f))
            
        for img_file in uploaded_images:
            if save_uploaded_file(img_file, sample_dir):
                saved_image_count += 1
        
        try:
            try:
                target_embedding = load_reference_embeddings(sample_dir)
                st.success("Reference character encoded successfully!")
            except SystemExit:
                st.error("Error generating character embedding. Please make sure images contain exactly one face.")
                return
        except Exception as e:
            st.error(f"Error processing images: {e}")
            return

        # --- Step 2: Process Video ---
        st.info("Processing video... This may take a while.")
        # Save video to workspace (overwrite existing)
        video_path = os.path.join(video_dir, uploaded_video.name)
        with open(video_path, "wb") as f:
            f.write(uploaded_video.getbuffer())

        try:
            video_capture = cv2.VideoCapture(video_path)
            total_frames = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = video_capture.get(cv2.CAP_PROP_FPS)
            if fps <= 0: fps = 24.0
            
            st_progress = st.progress(0)
            st_status = st.empty()
            
            detected_frames = []
            frame_idx = 0
            
            while True:
                ret, frame = video_capture.read()
                if not ret:
                    break
                    
                if frame_idx % 10 == 0:
                    st_progress.progress(min(frame_idx / total_frames, 1.0))
                    st_status.text(f"Scanning frame {frame_idx}/{total_frames}...")

                small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
                # Ensure contiguous
                rgb_small_frame = np.ascontiguousarray(small_frame[:, :, ::-1])
                
                face_locations = face_recognition.face_locations(rgb_small_frame)
                
                if face_locations:
                    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
                    for encoding in face_encodings:
                        match = face_recognition.compare_faces([target_embedding], encoding, tolerance=tolerance)
                        if match[0]:
                            detected_frames.append(frame_idx)
                            break 
                
                frame_idx += 1

            video_capture.release()
            st_progress.progress(1.0)
            st_status.text("Video processing complete!")
            
            # --- Step 3: results ---
            segments = consolidate_segments(detected_frames, fps, continuity_threshold_seconds=continuity)
            st.session_state.segments = segments
            
            # Generate Report Text
            report_lines = []
            report_lines.append(f"# [{uploaded_video.name}] - Character Detection Report")
            for start_F, end_F in segments:
                s_time = frame_to_timecode(start_F, fps)
                e_time = frame_to_timecode(end_F, fps)
                dur = (end_F - start_F) / fps
                report_lines.append(f"{s_time} - {e_time} (Duration: {dur:.3f}s)")
            
            st.session_state.report_text = "\n".join(report_lines)
            
            # --- Step 4: Supercut ---
            if generate_supercut and segments:
                st.info("Generating supercut video...")
                supercut_path = os.path.join(workspace, "supercut.mp4")
                # remove old if exists
                if os.path.exists(supercut_path):
                    os.remove(supercut_path)
                    
                success = create_supercut(video_path, segments, fps, supercut_path)
                if success:
                    st.session_state.supercut_path = supercut_path
                else:
                    st.error("Failed to generate supercut.")
            
            st.session_state.processing_complete = True
            st.rerun()

        except Exception as e:
            st.error(f"An error occurred: {e}")

    # Display Results (Persistent)
    if st.session_state.processing_complete:
        st.divider()
        st.header("Results")
        
        if not st.session_state.segments:
            st.warning("No appearances detected.")
        else:
            # Report
            st.text_area("Report", st.session_state.report_text, height=200)
            st.download_button(
                label="Download Report",
                data=st.session_state.report_text,
                file_name="character_report.txt",
                mime="text/plain"
            )
            
            # Supercut
            if st.session_state.supercut_path and os.path.exists(st.session_state.supercut_path):
                st.subheader("Supercut Video")
                st.video(st.session_state.supercut_path)
                with open(st.session_state.supercut_path, "rb") as f:
                    st.download_button(
                        label="Download Supercut Video",
                        data=f,
                        file_name="supercut.mp4",
                        mime="video/mp4"
                    )

if __name__ == "__main__":
    main()
