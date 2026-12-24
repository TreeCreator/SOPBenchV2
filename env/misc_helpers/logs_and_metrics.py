"""File for logging runtime data and recording metrics."""

from env.helpers import strip_ansi, RESET, RED, GREEN
from env.misc_helpers.basic_read_and_write import write_data_file, clean_files

import logging
import os
import sys
import json
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
from opentelemetry.sdk.metrics import MeterProvider, Meter, Counter, Histogram
from opentelemetry.sdk.metrics.export import Metric, MetricExporter, MetricExportResult, PeriodicExportingMetricReader, MetricsData, ResourceMetrics
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.metrics._internal.point import NumberDataPoint, HistogramDataPoint

NULL_LOGGER = logging.getLogger("null")
if not NULL_LOGGER.handlers: NULL_LOGGER.addHandler(logging.NullHandler())
NULL_LOGGER.propagate = False


"""logging, used for debugging the service"""

_current_logger: ContextVar[logging.Logger] = ContextVar(
    "current_logger",
    default=NULL_LOGGER,
)

def set_logger(logger: logging.Logger | None):
    return _current_logger.set(logger or NULL_LOGGER)

def reset_logger(token):
    _current_logger.reset(token)

def get_logger() -> logging.Logger:
    return _current_logger.get()

_transform_logger: ContextVar[logging.Logger | None] = ContextVar(
    "transform_logger",
    default=None,
)

def set_transform_logger(logger: logging.Logger | None):
    return _transform_logger.set(logger)

def reset_transform_logger(token):
    _transform_logger.reset(token)

def get_transform_logger() -> logging.Logger:
    transform_logger = _transform_logger.get()
    if transform_logger is None:
        raise RuntimeError("transform logger not initialized")
    return transform_logger

def log_file_only_message(logger: logging.Logger, message: str, level: int = logging.INFO):
    """Emit a log record to file handlers only, bypassing console handlers."""
    if logger is None or not hasattr(logger, "makeRecord") or not hasattr(logger, "handlers"):
        return
    record = logger.makeRecord(
        logger.name,
        level,
        fn="",
        lno=0,
        msg=message,
        args=(),
        exc_info=None,
    )
    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler) and record.levelno >= handler.level:
            handler.handle(record)

class TqdmLoggingHandler(logging.Handler):
    """Custom logging handler that uses tqdm.write() to avoid breaking progress bars."""
    def __init__(self, level=logging.NOTSET):
        super().__init__(level)
    def emit(self, record):
        try:
            msg = self.format(record)
            tqdm.write(msg)
            self.flush()
        except Exception:
            self.handleError(record)

class ColorRemoverFormatter(logging.Formatter):
    """Colors "FAILED" as red and "SUCCEEDED" as green."""
    def format(self, record):
        msg = super().format(record)
        return strip_ansi(msg)

class ColorFormatter(logging.Formatter):
    """Colors "FAILED" as red and "SUCCEEDED" as green."""
    def format(self, record):
        msg = super().format(record)
        message = record.getMessage()
        if "FAIL" in message: msg = f"{RED}{msg}{RESET}"
        elif "SUCCESS" in message: msg = f"{GREEN}{msg}{RESET}"
        return msg


class _FailureReportingFileHandler(logging.FileHandler):
    """Report swallowed logging emit failures to an operation owner."""

    def __init__(
        self,
        filename: str,
        *,
        encoding: str,
        error_callback: Callable[[BaseException], None],
    ) -> None:
        super().__init__(filename, encoding=encoding)
        self._error_callback = error_callback

    def handleError(self, record: logging.LogRecord) -> None:
        error = sys.exc_info()[1]
        self._error_callback(
            error
            if error is not None
            else RuntimeError("file logging failed without exception evidence")
        )

def setup_logger(
    logs_dir: str | Path = "logs",
    prefix: str = "run",
    timestamp: str | None = None,
    *,
    suffix: str | None = None,
    cleanup_prefix: str | tuple[str, ...] | list[str] | None = None,
    console_print: bool = False,
    severity_level: int = 10,
    num_max_files: int = 5,
    tqdm_support: bool = True,
    enable_file_logging: bool = True
    ,
    include_timestamp: bool = True,
    handler_filters: Sequence[logging.Filter] = (),
    handler_error_callback: Callable[[BaseException], None] | None = None,
) -> tuple[logging.Logger, str | None]:
    """
    Sets up a logger that writes all messages for the current program run
    into a timestamped log file inside `logs_dir`.
    
    Here are the severity levels:
    *  0: logging.NOTSET
    * 10: logging.DEBUG
    * 20: logging.INFO
    * 30: logging.WARNING
    * 40: logging.ERROR
    * 50: logging.CRITICAL

    Args:
        logs_dir (str): Directory to store log files.
        prefix (str): Custom prefix for the log filename.
        cleanup_prefix (str | tuple[str, ...] | list[str] | None): Prefix or prefixes used to group files for cleanup. Defaults to `prefix`.
        console_print (bool): Prints to the console if True.
        severity_level (int): Determines what messages at this severity level and above is recorded, usually set at 10 to capture everything.
        num_max_files (int): maximum number of log files before the oldest file is deleted
        tqdm_support (bool): Whether to use print or tqdm.write to support a tqdm progress bar or not.

    Returns:
        logging.Logger: Configured logger instance.
    """
    if include_timestamp and timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # Create logger
    if include_timestamp:
        logger_name = f"{prefix}-{timestamp}" if suffix is None else f"{prefix}-{timestamp}-{suffix}"
    else:
        logger_name = prefix if suffix is None else f"{prefix}-{suffix}"
    logger = logging.getLogger(logger_name)
    logger.setLevel(severity_level)  # numeric to value conversion in the function description
    logger.propagate = False
    close_logger_handlers(logger) # avoid duplicate handlers if called multiple times
    # Console handler
    if console_print:
        if tqdm_support:
            tqdm_handler = TqdmLoggingHandler()
            tqdm_handler.setFormatter(ColorFormatter("%(asctime)s [%(levelname)s] %(message)s"))
            logger.addHandler(tqdm_handler)
        else:
            console_handler = logging.StreamHandler()
            console_handler.setFormatter(ColorFormatter("%(asctime)s [%(levelname)s] %(message)s"))
            logger.addHandler(console_handler)
    # Create the log file
    log_path = None
    if enable_file_logging:
        # Ensure directory exists
        os.makedirs(logs_dir, exist_ok=True)
        # Timestamped filename
        log_filename = f"{logger_name}.log"
        log_path = os.path.join(logs_dir, log_filename)
        # File handler
        file_handler = (
            logging.FileHandler(log_path, encoding="utf-8")
            if handler_error_callback is None
            else _FailureReportingFileHandler(
                log_path,
                encoding="utf-8",
                error_callback=handler_error_callback,
            )
        )
        for handler_filter in handler_filters:
            file_handler.addFilter(handler_filter)
        file_formatter = ColorRemoverFormatter("%(asctime)s [%(levelname)s] %(message)s")
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)
        # Clean up old log files (keep only most recent)
        clean_files(logs_dir, cleanup_prefix or prefix, num_max_files, logger=logger)
        # Return the logger
        logger.info(f"Logging initialized → {log_path}")
    # Return the logger
    return logger, log_path

def setup_printing_logger(name: str = "print_logger") -> logging.Logger:
    """sets up a logger that only prints"""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(logging.INFO)
        handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        logger.addHandler(handler)
    return logger

def read_log(logs_dir: str, prefix: str, latest: bool = True) -> str | None:
    """
    Reads the contents of a log file from `logs_dir`.

    Args:
        logs_dir (str): Directory containing logs.
        prefix (str): Prefix of log files (e.g., "run" or "experiment").
        latest (bool): If True, reads the most recent log file.

    Returns:
        Optional[str]: The log contents as a single string, or None if not found.
    """
    if not os.path.exists(logs_dir): return None
    files = sorted([f for f in os.listdir(logs_dir) if f.startswith(prefix) and f.endswith(".log")])
    if not files: return None
    log_file = files[-1] if latest else files[0]
    log_path = os.path.join(logs_dir, log_file)
    with open(log_path, "r", encoding="utf-8") as f: return f.read()

def close_logger_handlers(
    logger: logging.Logger | None,
    *,
    error_callback: Callable[[BaseException], None] | None = None,
):
    """Flushes, removes, and closes all handlers attached to the logger."""
    if logger is None: return
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        try:
            handler.flush()
        except BaseException as error:
            if error_callback is not None:
                error_callback(error)
        try:
            handler.close()
        except BaseException as error:
            if error_callback is not None:
                error_callback(error)


"""metrics orchestration for runtime"""

_provider: ContextVar[MeterProvider | None] = ContextVar("provider", default=None) # manages the meters and exporters
_meter: ContextVar[Meter | None] = ContextVar("meter", default=None) # metrics factory, making counters and histograms
_metrics: ContextVar[dict | None] = ContextVar("metrics", default=None) # dictionary that holds the metrics of the runtime

def set_provider_meter_metrics(provider: MeterProvider | None, meter: Meter | None, metrics: dict | None):
    _provider.set(provider)
    _meter.set(meter)
    _metrics.set(metrics)

def get_provider_meter_metrics() -> tuple[MeterProvider, Meter, dict]:
    provider = _provider.get()
    meter = _meter.get()
    metrics = _metrics.get()
    if provider is None or meter is None or metrics is None: raise RuntimeError("meter provider, meter, or metrics not initialized")
    return provider, meter, metrics

def setup_provider_meter_metrics(workflow_name:str, exporter_kwargs:dict) -> tuple[MeterProvider, Meter, dict, str]:
    """dynamically creates the metrics based on the associated metric templates"""
    exporter = FileMetricExporter(**exporter_kwargs)
    metrics_path = exporter.get_metrics_path()
    reader = PeriodicExportingMetricReader(exporter, export_interval_millis=10000)
    provider = MeterProvider(resource=Resource.create({"service.name": workflow_name}), metric_readers=[reader])
    meter = provider.get_meter(f"{workflow_name} meter")
    current_module = sys.modules[__name__]
    setup_metrics_workflow_name = f"setup_metrics_{workflow_name}"
    setup_metrics_workflow: Callable | None = getattr(current_module, setup_metrics_workflow_name, None)
    if not setup_metrics_workflow: raise RuntimeError(f"meter setup with {setup_metrics_workflow_name} name not found")
    metrics: dict = setup_metrics_workflow(meter)
    return provider, meter, metrics, metrics_path

class Metric_Template:
    """template of a metric"""
    def __init__(self, name: str, unit: str = "", description: str = ""):
        self.name = name
        self.unit = unit
        self.description = description

def setup_metrics_from_metric_templates(meter: Meter, metric_templates: list[Metric_Template]) -> dict[str,Metric]:
    """sets up the dictionary of metrics from the metric templates"""
    metrics = {}
    for mt in metric_templates:
        if "counter" in mt.name: metrics[mt.name] = meter.create_counter(name=mt.name, unit=mt.unit, description=mt.description)
        elif "histogram" in mt.name: metrics[mt.name] = meter.create_histogram(name=mt.name, unit=mt.unit, description=mt.description)
        else: raise RuntimeError(f"metric {mt.name} isn't one of the defined metric types in setup_metrics_from_keys")
    return metrics

def get_metrics(workflow_name:str) -> tuple[Counter|Histogram, ...]:
    """
    Retrieves the metrics of a particular function or workflow as a tuple.
    List of metrics and their names for what workflows are listed in logs_and_metrics.py.
    """
    _, _, metrics = get_provider_meter_metrics()
    current_module = sys.modules[__name__]
    workflow_metric_templates_name = f"_metric_templates_{workflow_name}"
    workflow_metric_templates: list[Metric_Template] | None = getattr(current_module, workflow_metric_templates_name, None)
    if not workflow_metric_templates: raise RuntimeError(f"metrics retrieval with the {workflow_metric_templates} name is not found")
    workflow_metrics: list[Counter|Histogram] = []
    for mt in workflow_metric_templates:
        metric = metrics.get(mt.name, None)
        if not metric: raise RuntimeError(f"metric {mt.name} is not found in metrics")
        workflow_metrics.append(metric)
    return tuple(workflow_metrics)

class FileMetricExporter(MetricExporter):
    """A simple OpenTelemetry exporter that writes metrics to a JSON file."""
    def __init__(
        self,
        metrics_directory: str,
        metrics_filename_prefix: str = "metrics",
        timestamp: str | None = None,
        include_timestamp: bool = True,
        num_max_files: int = 20,
        logger: logging.Logger | None = None
    ):
        super().__init__()
        self.directory = metrics_directory
        self.prefix = metrics_filename_prefix
        if include_timestamp:
            if timestamp is None: timestamp = datetime.now().isoformat()
            self.filename = f"{metrics_filename_prefix}-{timestamp}.json"
            init_option = "a"
        else:
            self.filename = f"{metrics_filename_prefix}.json"
            init_option = "w"
        self.num_max_files = num_max_files
        self.logger = logger
        write_data_file("[", self.directory, self.filename, option=init_option)
        self.first_export = True
    def get_metrics_path(self) -> str: return os.path.join(self.directory, self.filename)
    def export(self, metrics: MetricsData, timeout_millis: int = 10000):
        data = []
        timestamp:str = datetime.now().isoformat()
        # Drill down into nested ResourceMetrics -> ScopeMetrics -> Metric
        list_metric = []
        for resource_metric in metrics.resource_metrics:
            for scope_metric in resource_metric.scope_metrics:
                for metric in scope_metric.metrics: list_metric.append(metric)
        # Collect information from each metric   
        for metric in list_metric:
            entry = {
                "timestamp": timestamp,
                "name": metric.name,
                "description": metric.description,
                "points": [],
            }
            for point in metric.data.data_points:
                # Collect base data
                dp = {
                    "attributes": dict(point.attributes.items() if point.attributes else []),
                    "start_time": point.start_time_unix_nano,
                    "time": point.time_unix_nano,
                }
                # Histogram
                if isinstance(point, HistogramDataPoint):
                    dp.update({
                        "count": point.count,
                        "sum": point.sum,
                        "bucket_counts": list(point.bucket_counts),
                        "explicit_bounds": list(point.explicit_bounds),
                    })
                # Counter or UpDownCounter
                elif isinstance(point, NumberDataPoint):
                    dp["value"] = point.value
                entry["points"].append(dp)
            data.append(entry)
        # Append to file
        metrics_str:str = ""
        for d in data:
            metrics_str += (',' if not self.first_export else '') + '\n' + json.dumps(d, indent=2)
            if self.first_export: self.first_export = False
        write_data_file(metrics_str, self.directory, self.filename, option='a')
        return MetricExportResult.SUCCESS
    def force_flush(self, timeout_millis: int = 10000): return MetricExportResult.SUCCESS
    def shutdown(self, timeout: int = 10000):
        write_data_file("\n]", self.directory, self.filename, option='a')
        clean_files(self.directory, self.prefix, self.num_max_files, logger=self.logger)
        return MetricExportResult.SUCCESS


"""metrics of operations, naming of these functions and metric template variables is critical"""

_metric_templates_generate_task = [
    Metric_Template("single_task_generation_attempt_counter", "count", ""),
    Metric_Template("single_task_generation_successful_attempt_counter", "count", ""),
    Metric_Template("single_task_generation_failed_attempt_counter", "count", ""),
    Metric_Template("single_task_generation_durations_histogram", "count", ""),
    Metric_Template("single_task_generation_retry_count_histogram", "count", ""),
]

def setup_metrics_generate_task(meter: Meter) -> dict:
    return setup_metrics_from_metric_templates(meter, _metric_templates_generate_task)

_metric_templates_generate_task_sequence = [
    Metric_Template("multi_task_generation_attempt_counter", "count", ""),
    Metric_Template("multi_task_generation_successful_attempt_counter", "count", ""),
    Metric_Template("multi_task_generation_failed_attempt_counter", "count", ""),
    Metric_Template("multi_task_generation_duration_histogram", "count", ""),
]

def setup_metrics_generate_task_sequence(meter: Meter) -> dict:
    additional_metrics = setup_metrics_generate_task(meter)
    metrics = setup_metrics_from_metric_templates(meter, _metric_templates_generate_task_sequence)
    metrics |= additional_metrics
    return metrics

def setup_metrics_generation_handler(meter: Meter) -> dict:
    additional_metrics = setup_metrics_generate_task_sequence(meter)
    return additional_metrics
