import queue

try:
    from pynput import keyboard as pynput_keyboard

    PYNPUT_AVAILABLE = True
except ImportError:
    PYNPUT_AVAILABLE = False
    print("Warning: pynput not installed. Keyboard backdoor will not work.")
    print("Install with: pip install pynput")

try:
    from visualizer import viz
except ImportError:
    viz = None


class KeyboardBackdoor:
    """
    Handles keyboard input as a backdoor for voice commands.
    When voice recognition isn't working, use keyboard to control the arm:
        W = up, A = left, S = down, D = right, I = in, O = out
    Uses pynput for system-level keyboard capture (independent of stdin).
    """

    def __init__(self, default_arm: str = "psa4"):
        self.default_arm = default_arm
        self.enabled = PYNPUT_AVAILABLE
        self.key_queue: "queue.Queue[str]" = queue.Queue()
        self.listener = None

        self.key_to_direction = {
            "w": "up",
            "a": "left",
            "s": "down",
            "d": "right",
            "i": "in",
            "o": "out",
        }

        self.special_keys = {
            "r": "reset",
            "p": "open",
            "e": "wakeword",
            "q": "quit",
        }

        self.valid_keys = set(self.key_to_direction.keys()) | set(self.special_keys.keys())

        if self.enabled:
            self._start_listener()

    def _on_key_press(self, key):
        try:
            if hasattr(key, "char") and key.char:
                char = key.char.lower()
                if char in self.valid_keys:
                    try:
                        self.key_queue.put_nowait(char)
                    except queue.Full:
                        pass
        except AttributeError:
            pass

    def _start_listener(self):
        if not PYNPUT_AVAILABLE:
            return

        try:
            self.listener = pynput_keyboard.Listener(on_press=self._on_key_press)
            self.listener.daemon = True
            self.listener.start()
        except Exception as e:
            print(f"Warning: Failed to start keyboard listener: {e}")
            self.enabled = False

    def stop_listener(self):
        if self.listener:
            try:
                self.listener.stop()
            except Exception:
                pass
            self.listener = None

    def check_for_input(self, timeout: float = 0.05):
        if not self.enabled:
            return None

        try:
            key = self.key_queue.get(timeout=timeout)
            return key
        except queue.Empty:
            return None

    def clear_queue(self):
        while not self.key_queue.empty():
            try:
                self.key_queue.get_nowait()
            except queue.Empty:
                break

    def key_to_command(self, key: str):
        direction = self.key_to_direction.get(key)
        if direction:
            arm_num = self.default_arm[-1] if self.default_arm else "4"
            return f"arm {arm_num} {direction}"

        special = self.special_keys.get(key)
        if special:
            arm_num = self.default_arm[-1] if self.default_arm else "4"
            if special == "reset":
                return f"arm {arm_num} reset"
            if special == "open":
                return f"arm {arm_num} open"
        return None

    def set_default_arm(self, arm_id: str):
        self.default_arm = arm_id

    def print_help(self):
        if viz is None:
            print("\n⚠️ Keyboard backdoor disabled (visualizer not available)")
            return

        if not self.enabled:
            print(f"\n{viz.colors['yellow']}⚠️ Keyboard backdoor disabled (pynput not installed){viz.colors['end']}")
            print(f"{viz.colors['yellow']}   Install with: pip install pynput{viz.colors['end']}\n")
            return

        print(f"\n{viz.colors['cyan']}╔══════════════════════════════════════╗{viz.colors['end']}")
        print(f"{viz.colors['cyan']}║   KEYBOARD CONTROLS                   ║{viz.colors['end']}")
        print(f"{viz.colors['cyan']}╠══════════════════════════════════════╣{viz.colors['end']}")
        print(f"{viz.colors['cyan']}║  E = Wakeword (backdoor)             ║{viz.colors['end']}")
        print(f"{viz.colors['cyan']}║  Q = Quit waked state                ║{viz.colors['end']}")
        print(f"{viz.colors['cyan']}║                                      ║{viz.colors['end']}")
        print(f"{viz.colors['cyan']}║  After wakeword:                     ║{viz.colors['end']}")
        print(f"{viz.colors['cyan']}║  W = Up      A = Left                ║{viz.colors['end']}")
        print(f"{viz.colors['cyan']}║  S = Down    D = Right               ║{viz.colors['end']}")
        print(f"{viz.colors['cyan']}║  I = In      O = Out                 ║{viz.colors['end']}")
        print(f"{viz.colors['cyan']}║  R = Reset   P = Open Jaw            ║{viz.colors['end']}")
        print(f"{viz.colors['cyan']}║                                      ║{viz.colors['end']}")
        print(f"{viz.colors['cyan']}║  Current arm: {self.default_arm:<22} ║{viz.colors['end']}")
        print(f"{viz.colors['cyan']}╚══════════════════════════════════════╝{viz.colors['end']}\n")
