import math
from droneguard_core import *

def sim(text):
    con = open_db(); alerts = run_text_scenario(con, text); return con, alerts

def rules_of(alerts): return {a["rule"] for a in alerts}

def test_truck_logged_with_context():
    con, _ = sim("12:00 | blue truck at main gate")
    d = rows(con, "SELECT * FROM detections")[0]
    assert (d["label"], d["color"], d["zone"]) == ("truck", "blue", "main_gate")

def test_alert_at_midnight():
    assert "after_hours_intrusion" in rules_of(sim("00:01 | person at main gate")[1])

def test_no_intrusion_alert_at_noon():
    assert sim("12:00 | person at main gate")[1] == []

def test_loitering_needs_dwell():
    assert "loitering" not in rules_of(sim("12:00:00 | person at main gate\n12:00:30 | person at main gate")[1])
    assert "loitering" in rules_of(sim("12:00:00 | person at main gate\n12:01:05 | person at main gate")[1])

def test_alerts_not_duplicated():
    _, a = sim("00:00:00 | person at main gate\n00:00:10 | person at main gate")
    assert len(a) == 1

def test_repeat_vehicle():
    assert "repeat_vehicle" in rules_of(sim("09:00 | blue truck at main gate\n12:00 | blue truck at main gate")[1])

def test_query_by_object_and_time():
    con, _ = sim("09:00 | blue truck at main gate\n14:00 | white car on street")
    assert len(search(con, "simulated", label="truck")) == 1
    assert search(con, "simulated", start="13:00")[0]["description"] == "white car on street"
    assert "truck" in offline_answer(con, "simulated", "show all truck events")

TEL = dict(latitude=19.8, longitude=75.9, rel_alt=42.0, gb_yaw=0.0, gb_pitch=-90.0, focal_len=24.0, dzoom_ratio=1.0)

def test_georeference_nadir():
    o = (19.8, 75.9)
    assert math.dist(pixel_to_ground(960, 540, 1920, 1080, TEL, o), (0, 0)) < 1e-6
    east, north = pixel_to_ground(960, 0, 1920, 1080, TEL, o)    # image top = heading (north)
    assert abs(east) < 1e-6 and north > 15

def test_one_frame_noise_raises_nothing():
    con = open_db(); a = Analyst(con, "v", min_hits=3)
    assert a.step(1, datetime(2026, 1, 1, 0, 1), [{"label": "person", "zone": "main_gate"}]) == []

def test_track_id_is_stable():
    con = open_db(); a = Analyst(con, "v")
    for i in range(5):
        a.step(i, datetime(2026, 1, 1, 12, 0, i), [{"label": "car", "ground": (i*3.0, 0.0)}])
    assert object_counts(con, "v") == [{"label": "car", "tracks": 1}]

def test_tiny_rooftop_car_rejected():
    assert not plausible("car", [500, 200, 545, 222], 1920, 1080, TEL)
    assert plausible("car", [300, 800, 365, 920], 1920, 1080, TEL)

def test_scattered_people_are_not_a_crowd():
    con = open_db(); a = Analyst(con, "v", min_hits=1)
    far = [{"label": "person", "ground": (i*20.0, 0.0)} for i in range(6)]
    close = [{"label": "person", "ground": (i*1.0, 0.0)} for i in range(6)]
    assert a.step(1, datetime(2026, 1, 1, 12), far) == []
    b = Analyst(open_db(), "v", min_hits=1)
    assert b.step(1, datetime(2026, 1, 1, 12), close)[0]["rule"] == "crowd"

def walk(zones, clip_end=None):
    a = Analyst(open_db(), "v", min_hits=2); got = []
    for i, z in enumerate(zones):
        dets = [] if z is None else [{"label": "person", "zone": z, "ground": (i*0.5, 0.0)}]
        got += a.step(i, datetime(2026, 1, 1, 12, 0, i), dets)
    if clip_end is not None:
        got += a.end_clip(99, datetime(2026, 1, 1, 12, 0, clip_end))
    return rules_of(got)

def test_person_comes_out():
    assert walk(["house_gate", "house_gate", "street", "street"]) == {"left_house"}

def test_person_goes_in():
    assert walk(["street", "street", "house_gate", None, None, None, None]) == {"entered_house"}

def test_passerby_is_ignored():
    assert walk(["street", "house_gate", "street", None, None, None, None]) == set()

def test_clip_ending_is_not_an_entry():
    assert walk(["street", "street", "house_gate"], clip_end=3) == set()

def test_zone_projection_round_trip():
    o = (GATE_REF["latitude"], GATE_REF["longitude"])
    g = pixel_to_ground(950, 400, 1920, 1080, LANE_REF, o)
    u, v = ground_to_pixel(g, 1920, 1080, LANE_REF, o)
    assert abs(u-950) < 0.01 and abs(v-400) < 0.01

def feed(analyst, path, label="person", conf=0.5, start=0):
    got = []
    for i, p in enumerate(path):
        dets = [] if p is None else [{"label": label, "ground": p, "conf": conf, "zone": "gate_front"}]
        got += analyst.step(start+i, datetime(2026, 1, 1, 12, 0, start+i), dets)
    return got

def test_static_weak_person_is_clutter():
    con = open_db(); a = Analyst(con, "video", min_hits=3)
    feed(a, [(10.0, 10.0)]*8); a.end_clip(99, datetime(2026, 1, 1, 12, 0, 9))
    assert sightings(con, "video", 3) == []

def test_parked_car_is_one_object_despite_dropouts():
    con = open_db(); a = Analyst(con, "v")
    feed(a, [(5.0, 5.0)]*4 + [None]*8 + [(5.3, 5.0)]*4, "car", 0.9)
    assert object_counts(con, "v") == [{"label": "car", "tracks": 1}]

def test_motorcycle_passing_gate_alerts_once():
    a = Analyst(open_db(), "v", min_hits=2)
    got = feed(a, [(0.0, y*3.0) for y in range(6)], "motorcycle", 0.8)
    assert [x["rule"] for x in got] == ["passed_gate"]

def test_person_goes_back_in_near_gate():
    a = Analyst(open_db(), "v", min_hits=2, gate=(0.0, 0.0))
    got = feed(a, [(8.0, 0), (6.5, 0), (5.0, 0), (3.5, 0), (2.5, 0), None, None, None])
    assert [x["rule"] for x in got] == ["entered_house"]

def test_static_weak_motorcycle_is_clutter():
    con = open_db(); a = Analyst(con, "video", min_hits=3)
    feed(a, [(10.0, 10.0)]*8, "motorcycle", 0.45); a.end_clip(99, datetime(2026, 1, 1, 12, 0, 9))
    assert sightings(con, "video", 3) == []

def test_rejected_object_and_its_alert_are_removed():
    con = open_db(); a = Analyst(con, "v", min_hits=2)
    feed(a, [(0.0, y*3.0) for y in range(6)], "tricycle", 0.8)
    tid = sightings(con, "v", 2)[0]["id"]
    apply_verdicts(con, "v", {tid: "none"})
    assert sightings(con, "v", 2) == [] and get_alerts(con, "v") == []

def test_wrong_label_is_corrected_in_index_and_alert():
    con = open_db(); a = Analyst(con, "v", min_hits=2)
    feed(a, [(0.0, y*3.0) for y in range(6)], "tricycle", 0.8)
    apply_verdicts(con, "v", {sightings(con, "v", 2)[0]["id"]: "motorcycle"})
    assert sightings(con, "v", 2)[0]["label"] == "motorcycle"
    assert get_alerts(con, "v")[0]["message"].startswith("Motorcycle passed")

def test_video_trucks_and_buses_become_cars():
    con = open_db(); a = Analyst(con, "video", min_hits=1)
    a.step(1, datetime(2026, 1, 1, 12), [{"label": "truck", "color": "white", "conf": 0.9},
                                         {"label": "bus", "color": "white", "conf": 0.9}])
    unify_labels(con)
    assert {d["label"] for d in rows(con, "SELECT label FROM detections")} == {"car"}
    assert rows(con, "SELECT description FROM frames")[0]["description"] == "2x white car"
    assert search(con, "video", label="truck") == []

def test_activity_log_line():
    con, _ = sim("12:00 | blue truck at main gate")
    assert activity_log(con, "simulated") == ["Blue truck spotted at main gate, 12:00."]
