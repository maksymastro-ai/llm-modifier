"""Entry point for the frozen (PyInstaller) app."""
import multiprocessing

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from llm_modifier.app import main
    main()
