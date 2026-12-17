class UIService:
    """UI-oriented helpers extracted from entry script."""

    def __init__(self, viz):
        self.viz = viz

    def show_startup(self):
        self.viz.clear_screen()
        self.viz.print_banner("INITIALIZING VPPV CONTROL SYSTEM", "cyan")
        print(f"{self.viz.status_indicator('loading', 'Loading configuration...')}")
        print(f"{self.viz.status_indicator('success', 'Configuration loaded successfully!')}")
        print(f"{self.viz.status_indicator('loading', 'Initializing vision player...')}")

    def show_startup_complete(self):
        print(f"{self.viz.status_indicator('success', 'System initialization complete!')}")

    def show_task_start(self, task_name, arm_name):
        self.viz.print_banner(f"STARTING {task_name.upper()} TASK", "magenta")
        print(f"{self.viz.status_indicator('robot', f'Using arm: {arm_name}')}")
        print(f"{self.viz.status_indicator('info', 'Initializing task environment...')}")

