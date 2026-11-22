"""Flight envelope measurement used in docs/design.md section 1.3.

Per move: sim/wall time, max deviation from the straight segment, overshoot,
peak speed, max tilt and mixer saturation steps. Deterministic.

Usage: python scripts/measure_envelope.py
"""
import numpy as np, time
from drone_agent.flight import FlightSession

trace = []
def on_step(s, sp, out):
    trace.append((s.pos.copy(), np.linalg.norm(s.vel), s.tilt, out.mix.saturated))
sess = FlightSession(on_step=on_step)

def seg_dev(p, a, b):
    ab = b - a; t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
    return np.linalg.norm(p - (a + t * ab)), t

def move(target, yaw=0.0):
    trace.clear(); a = sess.state().pos.copy(); b = np.array(target, float)
    w0 = time.perf_counter(); r = sess.fly_to(b, yaw=np.radians(yaw)); w = time.perf_counter() - w0
    if not trace:
        print(f"{str(np.round(a,2)):>18} -> {str(b):>16} {r.status.value}: {r.message}"); return r
    P = np.array([t[0] for t in trace])
    devs = [seg_dev(p, a, b)[0] for p in P]
    dirn = (b - a) / max(np.linalg.norm(b - a),1e-9)
    over = max(0.0, max(np.dot(P - b, dirn))) if len(P) else 0
    print(f"{str(np.round(a,2)):>18} -> {str(b):>16} yaw={yaw:5.0f}  {r.status.value:8s} sim={r.sim_elapsed_s:5.2f}s wall={w*1000:6.0f}ms "
          f"dist={np.linalg.norm(b-a):4.2f} maxdev={max(devs):.3f} overshoot={over:.3f} vmax={max(t[1] for t in trace):.2f} "
          f"tilt={r.max_tilt_deg:5.1f} sat={r.saturated_steps}")
    return r

sess.reset()
move((0,0,1.0)); move((2,1,1.5)); move((-2,1,1.5)); move((-2,-3,1.0)); move((3,3,3.0)); move((2,2,3.0)); move((-3,-3,0.5))
move((-3,-3,0.5), yaw=90); move((-3,-3,0.5), yaw=-180); move((0,0,0.3)); move((0,0,2.0))
trace.clear(); r = sess.land(); print("land", r.status.value, r.sim_elapsed_s, r.final_state.pos.round(3))
# Low-altitude flight & short hops (gate / obstacle-style)
sess.reset(); move((0,0,1.0))
for t in [(0.5,0,1.0),(1.0,0,1.0),(1.0,0.3,1.0),(1.5,0.3,1.2),(3.5,0.3,1.2)]: move(t)
print("rejects:", sess.fly_to((5,0,1)).message, "|", sess.fly_to((0,0,0.1)).message)
sess.close()
