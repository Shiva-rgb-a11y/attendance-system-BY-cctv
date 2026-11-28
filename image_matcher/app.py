"""Local dashboard: streamlit run image_matcher/app.py."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

# Support IDE "Run Python File" and direct Python launches as well as Streamlit.
# Streamlit executes this file again with an active context; do not relaunch then.
if __name__ == '__main__' and get_script_run_ctx(suppress_warning=True) is None:
    from streamlit.web import cli
    sys.argv = ['streamlit', 'run', str(Path(__file__).resolve()),
                '--server.address', '127.0.0.1', '--server.port', '8501',
                '--server.headless', 'true', '--browser.gatherUsageStats', 'false',
                *sys.argv[1:]]
    raise SystemExit(cli.main())

from database import ROOT, statistics
from indexer import build_index
from matcher import validate_image
from pipeline import process_upload, browser_video, IMAGE_TYPES


def play_video(path):
    try:
        st.video(str(browser_video(path)), format='video/webm')
    except Exception as exc:
        st.warning(f'Preview unavailable: {exc}. Download the MP4 below.')

st.set_page_config(page_title='Atten | Detection Studio', page_icon='◎', layout='wide')
st.markdown('''<style>
.stApp {background:#0c1320;color:#e7edf7}
[data-testid="stSidebar"] {background:#111e30}
[data-testid="stMetric"] {background:#152237;border:1px solid #283a50;padding:18px;border-radius:14px}
h1,h2,h3 {letter-spacing:-.025em}
.eyebrow {color:#57dbc0;font-size:12px;letter-spacing:3px;font-weight:700}
.flow {background:#152237;border:1px solid #283a50;padding:20px;border-radius:14px;color:#b6c8e0;margin:20px 0}
</style>''', unsafe_allow_html=True)
with st.sidebar:
    st.title('◎ Atten')
    st.caption('DETECTION STUDIO')
    st.divider()
    st.subheader('Dataset connection')
    st.caption('Local SQLite · outputs/image_index.db')
    force = st.checkbox('Revalidate every indexed file')
    if st.button('Update dataset index', use_container_width=True):
        bar = st.progress(0)
        try:
            report = build_index(force=force, progress=lambda n, total: bar.progress(n / max(total, 1)))
            (ROOT / 'outputs/index_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            st.session_state.pop('result', None)
            st.success('Dataset index updated')
            with st.expander('Index report'):
                st.json(report)
        except Exception as exc:
            st.error(str(exc))
    st.divider()
    st.caption('Uploads are removed after processing. Reports and detection outputs remain in outputs/dashboard_runs; remove those runs when no longer needed.')
st.markdown('<p class="eyebrow">LOCAL VISION WORKSPACE</p>', unsafe_allow_html=True)
st.title('See the pipeline. Explore your data.')
st.caption('Face detection, video processing, and dataset file lookup in one workspace.')
stats = statistics()
a, b, c = st.columns(3)
a.metric('Indexed photographs', f"{stats['total_images']:,}")
b.metric('Stored subject labels', f"{stats['unique_subject_ids']:,}")
c.metric('Database', 'Ready' if stats['last_indexed_at'] else 'Needs indexing')
st.markdown('<div class="flow">01 / Upload media &nbsp; → &nbsp; 02 / Detect faces &nbsp; → &nbsp; 03 / Review crops &nbsp; → &nbsp; 04 / Check exact files</div>', unsafe_allow_html=True)
left, right = st.columns([1.15, 1], gap='large')
with left:
    st.subheader('The pipeline in action')
    st.caption('Your annotated demonstration · person tracks and face quality')
    demo = ROOT / 'face_detection/outputs/annotated_video.mp4'
    if demo.is_file():
        play_video(demo)
        st.download_button('Download demonstration', demo.read_bytes(), 'annotated_video.mp4', 'video/mp4')
    else:
        st.info('The demonstration video is not available yet.')
    st.caption('Track IDs follow trajectories within a video; they do not identify people.')
with right:
    st.subheader('Analyze your media')
    st.caption('Photograph or video · up to 200 MB')
    upload = st.file_uploader('Choose a photo or video', type=['jpg','jpeg','png','mp4','mov','avi','mkv','webm'], on_change=lambda: st.session_state.pop('result', None))
    valid = upload is not None
    if upload is not None and Path(upload.name).suffix.lower() in IMAGE_TYPES:
        try:
            validate_image(upload)
            st.image(upload, width=220)
        except Exception as exc:
            valid = False
            st.error(f'Invalid photograph: {exc}')
    st.info('Lookup checks identical file bytes, not identity. New photos and crops usually have different bytes. No exact match does not mean the person is absent.')
    if not stats['last_indexed_at']:
        st.warning('Update the dataset index to enable file lookup. Detection is available now.')
    if st.button('Run analysis', type='primary', disabled=not valid, use_container_width=True):
        st.session_state.pop('result', None)
        with st.status('Running detection pipeline…', expanded=True) as status:
            line = st.empty()
            try:
                result = process_upload(upload, bool(stats['last_indexed_at']), progress=line.text)
                st.session_state['result'] = result
                status.update(label='Analysis complete' if result['status'] == 'complete' else 'Analysis failed', state='complete' if result['status'] == 'complete' else 'error', expanded=False)
            except Exception as exc:
                status.update(label='Analysis failed', state='error')
                st.error(str(exc))

def show_lookup(result):
    if result is None:
        st.caption('File lookup not run: database has not been indexed.')
    elif result['matches']:
        st.success(f"Exact file found · {len(result['matches'])} stored record(s)")
        st.dataframe([{k: row[k] for k in ('subject_id', 'username', 'filename', 'dataset_split')} for row in result['matches']], hide_index=True, use_container_width=True)
    else:
        st.warning('No exact file match — identity not determined')

result = st.session_state.get('result')
if result:
    st.divider()
    st.subheader('Analysis results')
    st.caption(result['filename'])
    if result['status'] == 'failed':
        st.error(result['error'])
    elif result['kind'] == 'photo':
        a, b = st.columns(2)
        with a:
            st.image(str(Path(result['folder']) / 'detection/detected.jpg'), caption='Detected face locations')
        with b:
            st.metric('Faces detected', len(result['faces']))
            if not result['faces']:
                st.info('No face passed the detection threshold. The detector can miss visible faces; this result is independent of the file lookup below.')
            st.caption('Database lookup for the original uploaded file')
            show_lookup(result.get('lookup'))
    else:
        summary = result['summary']
        a, b, c = st.columns(3)
        a.metric('Frames processed', summary['total_frames_processed'])
        b.metric('Local tracks', summary['unique_local_ids'])
        c.metric('Selected face crops', len(result['faces']))
        video = Path(summary['output_video_path'])
        play_video(video)
        st.download_button('Download annotated video', video.read_bytes(), 'annotated_video.mp4', 'video/mp4')
        if not result['faces']:
            st.info('No faces passed quality and track checks. This does not establish absence of people.')
        page = st.number_input('Crop page', min_value=1, max_value=max(1, (len(result['faces'])+11)//12), step=1)
        for face in result['faces'][(page-1)*12:page*12]:
            with st.expander(f"Track {face['local_track_id']} · rank {face['quality_rank']} · quality {float(face['overall_quality_score']):.1f}"):
                st.image(face['image_path'], width=180)
                st.caption(f"Time: {float(face['timestamp_seconds']):.2f}s · exact-file lookup for this crop")
                show_lookup(face.get('lookup'))
    st.download_button('Download analysis report', json.dumps(result, indent=2), 'analysis.json', 'application/json')
    st.caption(f"Saved run: {result['folder']}")
