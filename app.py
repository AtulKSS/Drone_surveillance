import os
import pandas as pd
import streamlit as st
from droneguard_core import *

st.set_page_config(page_title="DroneGuard", page_icon="🛡️", layout="wide")
st.title("🛡️ DroneGuard: drone security analyst")
st.caption("Searchable frame index backed by the processed-video SQLite database.")

try:
    os.environ.setdefault("GEMINI_API_KEY", st.secrets["GEMINI_API_KEY"])
except Exception:
    pass

DB_PATH = "droneguard_v2.db"
source = st.sidebar.radio("Data source", ["Drone video (processed)", "Simulated day (editable)"])
if source.startswith("Drone"):
    if not os.path.exists(DB_PATH):
        st.info("No processed video database found. Process a video first.")
        st.stop()
    con, run = open_db(DB_PATH), "video"
    unify_labels(con)
else:
    text = st.sidebar.text_area("One frame per line: HH:MM:SS | description", SAMPLE_SCENARIO, height=260)
    con, run = open_db(), "simulated"
    try:
        run_text_scenario(con, text)
    except ValueError:
        st.error("Each line must look like: 12:00:00 | blue truck at main gate")
        st.stop()
    st.sidebar.caption("These frames are simulated, not from the drone video.")

alerts, counts = get_alerts(con, run), object_counts(con, run, min_hits_for(run))
st.success(summarize(con, run))
if source.startswith("Drone") and os.path.exists("scene.txt"):
    st.write("**AI scene description:** " + open("scene.txt").read())

a, b, c = st.columns(3)
a.metric("Frames indexed", len(search(con, run)))
b.metric("Tracked objects", sum(x["tracks"] for x in counts))
c.metric("Alerts", len(alerts))

t1, t0, t2, t3, t4 = st.tabs(["Alerts", "Activity log", "Frame index & search", "Objects", "Ask the agent"])
with t1:
    if not alerts:
        st.write("No alerts raised.")
    for x in alerts:
        show_alert = {"HIGH": st.error, "MEDIUM": st.warning}.get(x["severity"], st.info)
        show_alert(f"**{x['severity']}** · {x['message']}  \n{x['recommendation']}")

with t0:
    for line in activity_log(con, run):
        st.write(line)

with t2:
    st.subheader("Search indexed frames")
    st.caption("Search by detected object label (for example car, person, truck) or by text in the frame description.")
    with st.form("frame_object_search"):
        qcol, bcol = st.columns([4, 1])
        object_query = qcol.text_input("Object / keyword", value="car", placeholder="e.g. car")
        submitted = bcol.form_submit_button("Search", use_container_width=True)
        f1, f2 = st.columns(2)
        start_time = f1.text_input("Start time (HH:MM)", value="00:00")
        end_time = f2.text_input("End time (HH:MM)", value="23:59")

    # Search the actual schema used by this notebook: frames + detections.
    # The current project database has an `alerts` table, not a separate `events` table.
    # Frame descriptions are also searched so contextual text can be found.
    if submitted:
        term = object_query.strip().lower()
        valid_times = (len(start_time) == 5 and len(end_time) == 5
                       and start_time[2] == ":" and end_time[2] == ":")
        if not valid_times:
            st.error("Enter times in HH:MM format, for example 09:00 and 17:30.")
        elif not term:
            st.warning("Enter an object or keyword to search.")
        else:
            found = rows(con, """
                SELECT f.run, f.frame, f.wall, f.lat, f.lon, f.alt,
                       f.description, f.image_path,
                       GROUP_CONCAT(DISTINCT d.label) AS detected_objects,
                       GROUP_CONCAT(DISTINCT d.track_id) AS track_ids,
                       GROUP_CONCAT(DISTINCT d.zone) AS zones,
                       MAX(d.conf) AS max_confidence
                FROM frames f
                LEFT JOIN detections d
                  ON d.run = f.run AND d.frame = f.frame
                WHERE f.run = ?
                  AND substr(f.wall, 12, 5) BETWEEN ? AND ?
                  AND (
                    EXISTS (
                      SELECT 1 FROM detections dx
                      WHERE dx.run=f.run AND dx.frame=f.frame
                        AND lower(dx.label) LIKE ?
                    )
                    OR lower(COALESCE(f.description, '')) LIKE ?
                  )
                GROUP BY f.run, f.frame, f.wall, f.lat, f.lon, f.alt,
                         f.description, f.image_path
                ORDER BY f.wall, f.frame
            """, (run, start_time, end_time, f"%{term}%", f"%{term}%"))
            st.session_state["droneguard_search_results"] = found
            st.session_state["droneguard_search_term"] = term

    if "droneguard_search_results" in st.session_state:
        found = st.session_state["droneguard_search_results"]
        term = st.session_state.get("droneguard_search_term", "")
        st.write(f"**{len(found)} matching indexed frame(s)** for `{term}`")
        if found:
            st.dataframe(pd.DataFrame(found).drop(columns=["image_path"], errors="ignore"),
                         use_container_width=True, hide_index=True)
            for row in found[:12]:
                with st.container(border=True):
                    st.markdown(f"**Frame {row['frame']} · {row['wall']}**")
                    st.write(row.get("description") or "No frame description stored.")
                    st.caption(
                        f"Objects: {row.get('detected_objects') or 'not recorded'} · "
                        f"Track IDs: {row.get('track_ids') or 'not recorded'} · "
                        f"Zones: {row.get('zones') or 'not recorded'}"
                    )
                    image_path = row.get("image_path")
                    if image_path and os.path.exists(image_path):
                        st.image(image_path, use_container_width=True)
        else:
            st.info("No matching frames found. Try another object or a wider time range.")

    st.divider()
    st.subheader("Browse frame index")
    c1, c2, c3 = st.columns(3)
    label = c1.selectbox("Object filter", ["any"] + sorted(PERSON | VEHICLES))
    zone = c2.selectbox("Zone filter", ["any"] + ZONE_NAMES)
    start, end = c3.slider("Hours", 0, 24, (0, 24))
    browsed = search(con, run, None if label == "any" else label,
                     f"{start:02d}:00", "23:59" if end == 24 else f"{end:02d}:00",
                     None if zone == "any" else zone)
    st.dataframe(pd.DataFrame(browsed), use_container_width=True, hide_index=True)
    images = [f for f in browsed if f.get("image_path") and os.path.exists(f["image_path"])]
    for i in range(0, min(len(images), 9), 3):
        cols = st.columns(3)
        for col, frame in zip(cols, images[i:i+3]):
            col.image(frame["image_path"], caption=f"{frame['wall'][11:19]} · {frame['description']}")

with t3:
    if counts:
        st.bar_chart(pd.DataFrame(counts).set_index("label"))
        st.caption("One row per tracked object, not per frame.")
        st.dataframe(pd.DataFrame(sightings(con, run)), hide_index=True)
    else:
        st.info("No tracked objects in this data source.")

with t4:
    q = st.text_input("Question", "What objects were in the video?")
    if st.button("Ask"):
        st.write(ask(con, run, q))

con.close()
