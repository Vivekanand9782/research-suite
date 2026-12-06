import os
import json
import time
import threading
from datetime import datetime, timezone

class PipelineLogger:
    def __init__(self, output_folder: str):
        self.log_path = os.path.join(output_folder, "pipeline_log.jsonl")
        self._local = threading.local()
        self.run_start = time.time()
        self.total_papers = 0
        self.total_errors = 0

        # Thread safety lock for counters and file I/O
        self._lock = threading.Lock()

        # Create output directory if it doesn't exist
        os.makedirs(output_folder, exist_ok=True)

    @property
    def current_paper(self) -> dict:
        if not hasattr(self._local, "current_paper"):
            self._local.current_paper = {}
        return self._local.current_paper

    @current_paper.setter
    def current_paper(self, val: dict):
        self._local.current_paper = val

    @property
    def paper_start(self) -> float:
        if not hasattr(self._local, "paper_start"):
            self._local.paper_start = 0.0
        return self._local.paper_start

    @paper_start.setter
    def paper_start(self, val: float):
        self._local.paper_start = val

    def start_paper(self, pdf_path: str):
        with self._lock:
            self.current_paper = {
                "pdf_file": os.path.basename(pdf_path),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "extraction_method": None,
                "errors": [],
                "processing_time_seconds": None
            }
            self.paper_start = time.time()

    def _ensure_paper_started(self):
        if not self.current_paper or "pdf_file" not in self.current_paper:
            raise RuntimeError("start_paper() must be called before logging paper-specific data.")

    def log_error(self, error_message: str):
        with self._lock:
            self._ensure_paper_started()
            self.current_paper["errors"].append(error_message)

    def finish_paper(self):
        with self._lock:
            self._ensure_paper_started()
            self.current_paper["processing_time_seconds"] = round(time.time() - self.paper_start, 2)

            # Accumulate run stats safely
            self.total_papers += 1
            self.total_errors += len(self.current_paper["errors"])

            # Append to JSONL safely
            with open(self.log_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(self.current_paper) + '\n')

            # Reset current paper state
            self.current_paper = {}
            self.paper_start = 0.0

    def print_run_summary(self):
        with self._lock:
            total_time = round(time.time() - self.run_start, 2)
            papers = self.total_papers
            errors = self.total_errors
            log_path = self.log_path

        print("\n" + "="*50)
        print(" PIPELINE RUN SUMMARY")
        print("="*50)
        print(f" Total Papers Processed: {papers}")
        print(f" Total Errors:           {errors}")
        print(f" Total Run Time:         {total_time} seconds")
        print(f" Log File Saved To:      {log_path}")
        print("="*50 + "\n")
