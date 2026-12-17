import os
import time

class ProgressVisualizer:
    def __init__(self):
        self.colors = {
            'red': '\033[91m',
            'green': '\033[92m',
            'yellow': '\033[93m',
            'blue': '\033[94m',
            'magenta': '\033[95m',
            'cyan': '\033[96m',
            'white': '\033[97m',
            'bold': '\033[1m',
            'underline': '\033[4m',
            'end': '\033[0m',
            'bg_red': '\033[101m',
            'bg_green': '\033[102m',
            'bg_blue': '\033[104m'
        }
        self.spinner_chars = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏']
        self.spinner_idx = 0

    def clear_screen(self):
        os.system('clear' if os.name == 'posix' else 'cls')

    def print_banner(self, text, color='cyan', width=60):
        border = '═' * width
        padding = (width - len(text) - 2) // 2
        padded_text = ' ' * padding + text + ' ' * padding
        if len(padded_text) < width - 2:
            padded_text += ' '
        print(f"{self.colors[color]}{self.colors['bold']}")
        print(f"╔{border}╗")
        print(f"║{padded_text}║")
        print(f"╚{border}╝")
        print(f"{self.colors['end']}")

    def print_robot_ascii(self):
        robot = f"""{self.colors['cyan']}{self.colors['bold']}
    ╭──────────────────────────────────────────────────────────────────────────────────────────╮
    │                                   🤖 VPPV CONTROL 🤖                                     │
    │     Visual Parsing, Perceptual Regressor, Policy Learning, Visual Servoing Controller    │
    ╰──────────────────────────────────────────────────────────────────────────────────────────╯

                                ██╗   ██╗██████╗ ██████╗ ██╗   ██╗
                                ██║   ██║██╔══██╗██╔══██╗██║   ██║
                                ██║   ██║██████╔╝██████╔╝██║   ██║
                                ╚██╗ ██╔╝██╔═══╝ ██╔═══╝ ╚██╗ ██╔╝
                                 ╚████╔╝ ██║     ██║      ╚████╔╝ 
                                  ╚═══╝  ╚═╝     ╚═╝       ╚═══╝  
{self.colors['end']}"""
        print(robot)

    def progress_bar(self, current, total, prefix='Progress', suffix='Complete', length=40, fill='█', empty='░'):
        percent = (current / total) * 100
        filled_length = int(length * current // total)
        bar = fill * filled_length + empty * (length - filled_length)
        if percent < 30:
            color = 'red'
        elif percent < 70:
            color = 'yellow'
        else:
            color = 'green'
        return f"{prefix} |{self.colors[color]}{bar}{self.colors['end']}| {percent:.1f}% {suffix}"

    def spinning_loader(self, text="Processing"):
        spinner = self.spinner_chars[self.spinner_idx % len(self.spinner_chars)]
        self.spinner_idx += 1
        return f"{self.colors['cyan']}{spinner}{self.colors['end']} {text}"

    def status_indicator(self, status, text):
        indicators = {
            'success': f"{self.colors['green']}✅{self.colors['end']}",
            'error': f"{self.colors['red']}❌{self.colors['end']}",
            'warning': f"{self.colors['yellow']}⚠️{self.colors['end']}",
            'info': f"{self.colors['blue']}ℹ️{self.colors['end']}",
            'loading': f"{self.colors['cyan']}⏳{self.colors['end']}",
            'robot': f"{self.colors['magenta']}🤖{self.colors['end']}",
            'camera': f"{self.colors['blue']}📷{self.colors['end']}",
            'target': f"{self.colors['red']}🎯{self.colors['end']}"
        }
        return f"{indicators.get(status, '•')} {text}"

    def print_arm_status(self, arm_connections):
        print(f"\n{self.colors['bold']}{self.colors['cyan']}🤖 ARM STATUS{self.colors['end']}")
        print("┌─────────┬──────────────┬─────────────┐")
        print("│   ARM   │    STATUS    │   INDICATOR │")
        print("├─────────┼──────────────┼─────────────┤")
        for arm_id, connected in arm_connections.items():
            status = "CONNECTED" if connected else "DISCONNECTED"
            indicator = "🟢" if connected else "🔴"
            color = 'green' if connected else 'red'
            print(f"│  {arm_id:5s}  │ {self.colors[color]}{status:12s}{self.colors['end']} │     {indicator}     │")
        print("└─────────┴──────────────┴─────────────┘")

    def print_task_progress(self, task_name, step, total_steps, current_action=""):
        progress = self.progress_bar(step, total_steps, f"{task_name} Step {step}/{total_steps}")
        print(f"\n{self.colors['bold']}{self.colors['magenta']} TASK EXECUTION{self.colors['end']}")
        print(f"Task: {self.colors['cyan']}{task_name.upper()}{self.colors['end']}")
        print(progress)
        if current_action:
            print(f"Action: {self.colors['yellow']}{current_action}{self.colors['end']}")
        print()

    def print_position_tracking(self, current_pos, target_pos, distance):
        print(f"\n{self.colors['bold']}{self.colors['blue']} POSITION TRACKING{self.colors['end']}")
        print(f"Current: [{current_pos[0]:7.3f}, {current_pos[1]:7.3f}, {current_pos[2]:7.3f}]")
        print(f"Target:  [{target_pos[0]:7.3f}, {target_pos[1]:7.3f}, {target_pos[2]:7.3f}]")
        if distance < 0.005:
            dist_color = 'green'
            status = " ON TARGET"
        elif distance < 0.02:
            dist_color = 'yellow'
            status = " APPROACHING"
        else:
            dist_color = 'red'
            status = " MOVING"
        print(f"Distance: {self.colors[dist_color]}{distance*1000:.1f}mm{self.colors['end']} {status}")

    def celebration_animation(self, task_name):
        print(f"{self.colors['green']}{self.colors['bold']}")
        print("╔══════════════════════════════════════════════════╗")
        print(f"║  {task_name.upper()} SUCCESSFULLY INITIALIZED!  ║")
        print("╚══════════════════════════════════════════════════╝")
        print(f"{self.colors['end']}")

    def print_menu_with_style(self, options, title="SELECT OPTION"):
        self.print_banner(title, 'magenta')
        for i, option in enumerate(options, 1):
            icon = "" if "voice" in option.lower() else "" if "calibration" in option.lower() else ""
            print(f"  {self.colors['cyan']}{i}){self.colors['end']} {icon} {self.colors['bold']}{option}{self.colors['end']}")
        print()

    # -------- High-level menus / prompts --------

    def show_main_menu_and_get_choice(self) -> str:
        """Display the main menu and return the user's choice ('1'-'8')."""
        self.clear_screen()
        self.print_robot_ascii()

        options = [
            "Aspiration",                      # 1
            "Gauze Manipulation",              # 2
            "Tissue Manipulation",             # 3
            "Vessel Clipping",                 # 4
            "Calibration",                     # 5
            "Read Current Tool Pose",          # 6
            "Calibration (Move to Center)",    # 7
            "Exit Program",                    # 8
        ]
        self.print_menu_with_style(options, "MAIN MENU")

        choice = input(f"{self.colors['cyan']}Enter your choice (1-8): {self.colors['end']}").strip()
        valid_choices = {"1", "2", "3", "4", "5", "6", "7", "8"}
        while choice not in valid_choices:
            print(f"{self.status_indicator('error', 'Invalid choice. Please try again.')}")
            choice = input(f"{self.colors['cyan']}Enter your choice (1-8): {self.colors['end']}").strip()
        return choice

    def show_post_task_menu_and_get_choice(self) -> str:
        """Show menu options after completing a manipulation task and return '1' or '2'."""
        self.print_banner("TASK COMPLETED", 'green')
        options = ["Go back to main menu", "Reset arm to initial pose"]
        self.print_menu_with_style(options, "WHAT'S NEXT?")

        choice = input(f"{self.colors['cyan']}Enter your choice (1-2): {self.colors['end']}").strip()
        while choice not in {"1", "2"}:
            print(f"{self.status_indicator('error', 'Invalid choice. Please try again.')}")
            choice = input(f"{self.colors['cyan']}Enter your choice (1-2): {self.colors['end']}").strip()
        return choice

viz = ProgressVisualizer()
