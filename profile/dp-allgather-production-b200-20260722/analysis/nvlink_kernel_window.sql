-- Run against the decompressed Nsight Systems SQLite export. This selects only
-- AllGather kernels launched by cudaGraphLaunch calls inside timed
-- serving_native:reference:* NVTX ranges, then joins B200 NVLink utilization
-- samples to the matching device and kernel window.
WITH timed_launches AS (
    SELECT
        runtime.correlationId,
        -- Nsight encodes globalPid in the upper bits of globalTid. CUPTI
        -- correlation IDs are process-local, so both fields are required.
        ((runtime.globalTid >> 24) << 24) AS globalPid
    FROM CUPTI_ACTIVITY_KIND_RUNTIME AS runtime
    JOIN StringIds AS runtime_name ON runtime_name.id = runtime.nameId
    JOIN NVTX_EVENTS AS nvtx
      ON nvtx.globalTid = runtime.globalTid
     AND runtime.start BETWEEN nvtx.start AND nvtx.end
    WHERE runtime_name.value = 'cudaGraphLaunch_v10000'
      AND nvtx.text LIKE 'serving_native:reference:%'
),
target_kernels AS (
    SELECT kernel.deviceId, kernel.start, kernel.end
    FROM CUPTI_ACTIVITY_KIND_KERNEL AS kernel
    JOIN StringIds AS kernel_name ON kernel_name.id = kernel.shortName
    JOIN timed_launches
      ON timed_launches.correlationId = kernel.correlationId
     AND timed_launches.globalPid = kernel.globalPid
    WHERE kernel_name.value LIKE 'ncclDevKernel_AllGather%'
),
distinct_nvlink_types AS (
    SELECT DISTINCT typeId
    FROM TARGET_INFO_GPU_METRICS
    WHERE metricName LIKE 'NVLink%'
),
device_metric_types AS (
    SELECT typeId, typeId - MIN(typeId) OVER () AS deviceId
    FROM distinct_nvlink_types
),
windowed_samples AS (
    SELECT
        kernel.deviceId,
        target.metricName,
        metrics.value
    FROM target_kernels AS kernel
    JOIN device_metric_types AS metric_type
      ON metric_type.deviceId = kernel.deviceId
    JOIN GPU_METRICS AS metrics
      ON metrics.typeId = metric_type.typeId
     AND metrics.timestamp BETWEEN kernel.start AND kernel.end
    JOIN TARGET_INFO_GPU_METRICS AS target
      ON target.typeId = metrics.typeId
     AND target.metricId = metrics.metricId
    WHERE target.metricName LIKE 'NVLink%'
)
SELECT
    deviceId,
    metricName,
    COUNT(*) AS samples,
    ROUND(AVG(value), 4) AS mean_percent,
    MAX(value) AS max_percent
FROM windowed_samples
GROUP BY deviceId, metricName
ORDER BY deviceId, metricName;
