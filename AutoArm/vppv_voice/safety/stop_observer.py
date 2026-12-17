"""Passive stopping-time estimates; never sends commands or reads control queues."""

from collections import deque
import math
import queue
import threading
import time

from safety.csrk_logger import log_behavior

LINEAR_THRESHOLD_M_S = 0.001
ANGULAR_THRESHOLD_RAD_S = math.radians(1.0)
SETTLE_S = 0.150
MAX_GAP_S = 0.100
TIMEOUT_S = 3.0
_observer = None


def reception_age(received, monotonic_now, wall_now):
    """RTI reception timestamps can use either local monotonic or Unix time."""
    ages = {"monotonic": monotonic_now - received, "unix": wall_now - received}
    clock = min(ages, key=lambda key: abs(ages[key]))
    return ages[clock], clock


def estimate_stop(samples, detected, now):
    """Samples are (local receipt monotonic seconds, linear norm, angular norm)."""
    quiet_start = previous = last_moving = None
    quiet_count = 0
    pre_stationary = False
    post_seen = False
    for stamp, linear, angular in samples:
        if stamp < detected - SETTLE_S - MAX_GAP_S or stamp > detected + TIMEOUT_S:
            continue
        if previous is not None and (stamp <= previous or stamp - previous > MAX_GAP_S):
            quiet_start, quiet_count, last_moving = None, 0, None
            pre_stationary = False
        previous = stamp
        if not all(math.isfinite(v) for v in (stamp, linear, angular)):
            quiet_start, quiet_count, last_moving = None, 0, None
            pre_stationary = False
            continue
        quiet = linear <= LINEAR_THRESHOLD_M_S and angular <= ANGULAR_THRESHOLD_RAD_S
        if not quiet:
            quiet_start, quiet_count = None, 0
            last_moving = stamp
            pre_stationary = False
        else:
            if quiet_start is None:
                quiet_start = stamp
            quiet_count += 1
        if stamp < detected:
            pre_stationary = bool(quiet and quiet_count >= 3 and stamp - quiet_start >= SETTLE_S
                                  and detected - stamp <= MAX_GAP_S)
            continue
        post_seen = True
        if quiet and quiet_count >= 3 and stamp - max(quiet_start, detected) >= SETTLE_S:
            result = dict(confirmed_after_detection_ms=(stamp - detected) * 1000,
                          linear_speed_m_s=linear, angular_speed_rad_s=angular)
            if pre_stationary:
                return dict(result, status="already_stationary", stopping_response_ms=None)
            if last_moving is None or quiet_start < detected:
                return dict(result, status="stationary_when_first_observed", stopping_response_ms=None,
                            stopping_response_upper_bound_ms=max(0.0, quiet_start - detected) * 1000)
            return dict(result, status="stopped", stopping_response_ms=(quiet_start - detected) * 1000,
                        stopping_response_lower_bound_ms=max(0.0, last_moving - detected) * 1000,
                        crossing_sample_interval_ms=(quiet_start - last_moving) * 1000)
    if now >= detected + TIMEOUT_S:
        fresh = post_seen and previous is not None and now - previous <= MAX_GAP_S
        return dict(status="timeout" if fresh else "feedback_unavailable", stopping_response_ms=None)
    return None


def _independent_reader(proxy):
    import rti.connextdds as dds

    source = proxy.sub_pose_twist_jaw_btvmt
    # Do NOT call node.create_data_reader: its cache would return the control reader.
    topic = proxy.node.topics[f"rt/csr/{proxy.arm_name}/measuredPoseTwistJaw_bTVMt"]
    qos = dds.DataReaderQos(source)  # This SDK copies QoS from a reader, not another QoS object.
    # A live reader's QoS includes its assigned endpoint identity. Reusing that
    # identity makes DDS reject a second reader on the same participant.
    protocol = qos.data_reader_protocol
    defaults = dds.DataReaderQos().data_reader_protocol
    protocol.rtps_object_id = defaults.rtps_object_id
    protocol.virtual_guid = defaults.virtual_guid
    qos.data_reader_protocol = protocol
    qos.reliability = dds.Reliability.best_effort  # Never demand publisher acknowledgements/retries.
    qos.history = dds.History.keep_last(1)
    return dds.DynamicData.DataReader(source.subscriber, topic, qos)


class _Observer:
    def __init__(self, proxy):
        self.proxy = proxy
        self.cancel = threading.Event()
        self.requests = queue.Queue(maxsize=8)
        self.thread = threading.Thread(target=self.run, name="StopTimeObserver", daemon=True)
        self.thread.start()

    def emit(self, request, result):
        log_behavior("EMERGENCY_STOP_FEEDBACK", **request, **result,
                     arm=str(getattr(self.proxy, "arm_name", "unknown")),
                     measurement="local_DDS_receipt_time_estimate",
                     linear_threshold_m_s=LINEAR_THRESHOLD_M_S,
                     angular_threshold_deg_s=math.degrees(ANGULAR_THRESHOLD_RAD_S),
                     settling_time_ms=SETTLE_S * 1000)

    def run(self):
        reader = None
        samples = deque(maxlen=800)
        pending, seen = [], deque(maxlen=32)
        last_source = None
        valid_samples = accepted_samples = source_rejections = receipt_rejections = 0
        last_received_age = None
        reception_clock = None
        try:
            reader = _independent_reader(self.proxy)
            reader.take()  # Discard retained samples at subscription startup.
            log_behavior("STOP_OBSERVER_READY", arm=str(self.proxy.arm_name))
            while not self.cancel.is_set():
                while True:
                    try:
                        request = self.requests.get_nowait()
                    except queue.Empty:
                        break
                    key = request["detected_monotonic"]
                    if key not in seen:
                        seen.append(key)
                        if len(pending) < 8:
                            pending.append(request)
                        else:
                            self.emit(request, dict(status="observer_busy", stopping_response_ms=None))
                for sample in reader.take():
                    data, info = sample
                    if not info.valid:
                        continue
                    valid_samples += 1
                    source = info.source_timestamp.to_secs()
                    received = info.reception_timestamp.to_secs()
                    now, wall = time.monotonic(), time.time()
                    last_received_age, reception_clock = reception_age(received, now, wall)
                    if not math.isfinite(received) or not 0 <= last_received_age <= MAX_GAP_S:
                        receipt_rejections += 1
                        continue
                    if not math.isfinite(source) or (last_source is not None and source <= last_source):
                        source_rejections += 1
                        continue
                    last_source = source
                    linear = math.sqrt(sum(float(data[f"twist.linear.{axis}"]) ** 2 for axis in "xyz"))
                    angular = math.sqrt(sum(float(data[f"twist.angular.{axis}"]) ** 2 for axis in "xyz"))
                    samples.append((now - last_received_age, linear, angular))
                    accepted_samples += 1
                now = time.monotonic()
                for request in pending[:]:
                    result = estimate_stop(samples, request["detected_monotonic"], now)
                    if result is not None:
                        result["reception_clock"] = reception_clock
                        if result["status"] in ("feedback_unavailable", "timeout"):
                            matched = reader.subscription_matched_status.current_count
                            result.update(matched_publishers=matched, valid_samples=valid_samples,
                                          accepted_samples=accepted_samples,
                                          rejected_source_timestamps=source_rejections,
                                          rejected_reception_timestamps=receipt_rejections,
                                          last_reception_age_ms=None if last_received_age is None else last_received_age * 1000,
                                          last_accepted_age_ms=None if not samples else (now - samples[-1][0]) * 1000,
                                          topic=f"rt/csr/{self.proxy.arm_name}/measuredPoseTwistJaw_bTVMt")
                            result["reason"] = ("no_publisher_matched" if matched == 0 else
                                                "no_valid_samples" if not valid_samples else
                                                "feedback_not_fresh_or_not_stationary; see rejection counts and sample age")
                        self.emit(request, result)
                        pending.remove(request)
                self.cancel.wait(0.01)
        except Exception as exc:
            log_behavior("STOP_OBSERVER_UNAVAILABLE", reason=str(exc))
        finally:
            self.cancel.set()
            while True:
                try:
                    pending.append(self.requests.get_nowait())
                except queue.Empty:
                    break
            for request in pending:
                self.emit(request, dict(status="feedback_unavailable", stopping_response_ms=None))
            if reader is not None:
                try:
                    reader.close()
                except Exception:
                    pass


def start(proxy):
    """Start/reuse an observer without waiting for DDS or taking a hardware sample."""
    global _observer
    try:
        if proxy is None:
            return
        if _observer is not None:
            if _observer.proxy is proxy and _observer.thread.is_alive() and not _observer.cancel.is_set():
                return
            _observer.cancel.set()
        _observer = _Observer(proxy)
    except Exception as exc:
        log_behavior("STOP_OBSERVER_UNAVAILABLE", reason=str(exc))


def stop():
    if _observer is not None:
        _observer.cancel.set()  # No join in teardown or robot control.


def observe_hold(proxy, detected_monotonic, detected_at_unix, trigger_source, hold_sent_monotonic):
    try:
        request = dict(detected_monotonic=detected_monotonic, detected_at_unix=detected_at_unix,
                       trigger_source=trigger_source, hold_sent_monotonic=hold_sent_monotonic)
        if (detected_monotonic is None or _observer is None or _observer.proxy is not proxy
                or _observer.cancel.is_set() or not _observer.thread.is_alive()):
            log_behavior("EMERGENCY_STOP_FEEDBACK", **request,
                         status="observer_unavailable", stopping_response_ms=None)
            return
        _observer.requests.put_nowait(request)
    except Exception as exc:
        log_behavior("EMERGENCY_STOP_FEEDBACK", status="observer_unavailable", reason=str(exc))
