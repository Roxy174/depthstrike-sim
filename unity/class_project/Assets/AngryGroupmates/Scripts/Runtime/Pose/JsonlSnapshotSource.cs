using System;
using System.Collections.Generic;
using UnityEngine;

namespace AngryGroupmates
{
    /// <summary>
    /// Replays a recorded JSONL snapshot file (one JSON object per line, schema
    /// v2) without any Python process running. Timestamps in the recording drive
    /// playback, so a 30 fps recording plays at the same speed it was captured.
    ///
    /// This is the fallback demo path: if the live tracker is unavailable, the
    /// same scene can run from a recording with the evidence badge set to
    /// "recorded".
    /// </summary>
    public sealed class JsonlSnapshotSource : MonoBehaviour, ISnapshotSource
    {
        [Tooltip("TextAsset containing one snapshot JSON object per line.")]
        public TextAsset jsonlFile;

        [Tooltip("Playback speed multiplier.")]
        public float playbackSpeed = 1f;

        [Tooltip("Loop back to the first frame after the recording ends.")]
        public bool loop = true;

        [Tooltip("Fallback rate used only when every timestamp is zero.")]
        public float fallbackFps = 30f;

        [Tooltip("Capture-camera reference used to map OpenCV camera space into the scene.")]
        public Transform poseCamera;

        [Tooltip("Hero root whose local space PoseFrame uses.")]
        public Transform heroRoot;

        private readonly SnapshotPoseAdapter adapter = new SnapshotPoseAdapter();
        private readonly List<PoseSnapshotDto> frames = new List<PoseSnapshotDto>();

        private float startTime;
        private double firstTimestamp;
        private double duration;
        private int lastAppliedIndex = -1;
        private string status = "idle";

        /// <summary>Human-readable replay state.</summary>
        public string Status => status;

        /// <summary>Adapter holding pose, game counters, projectiles and events.</summary>
        public SnapshotPoseAdapter Adapter => adapter;

        private void Awake()
        {
            if (poseCamera == null)
            {
                GameObject poseCameraObject = GameObject.Find("Pose Camera");
                if (poseCameraObject != null) poseCamera = poseCameraObject.transform;
            }

            if (heroRoot == null) heroRoot = transform;

            if (poseCamera == null)
            {
                Debug.LogError("[AngryGroupmates] JsonlSnapshotSource has no Pose Camera reference; camera-space joints cannot be mapped.");
            }

            LoadFile();
            startTime = Time.time;
        }

        /// <summary>
        /// Parses every non-empty line once at startup. A malformed line is
        /// skipped with a warning instead of aborting the whole replay.
        /// </summary>
        private void LoadFile()
        {
            if (jsonlFile == null)
            {
                status = "no file";
                Debug.LogError("[AngryGroupmates] JsonlSnapshotSource has no JSONL file assigned.");
                return;
            }

            string[] lines = jsonlFile.text.Split('\n');
            for (int i = 0; i < lines.Length; i++)
            {
                string line = lines[i].Trim().TrimStart('﻿');
                if (line.Length == 0) continue;

                try
                {
                    PoseSnapshotDto dto = JsonUtility.FromJson<PoseSnapshotDto>(line);
                    if (dto != null) frames.Add(dto);
                }
                catch (Exception e)
                {
                    Debug.LogWarning($"[AngryGroupmates] Skipping malformed JSONL line {i + 1}: {e.Message}");
                }
            }

            if (frames.Count > 0)
            {
                firstTimestamp = frames[0].timestamp_s;
                duration = frames[frames.Count - 1].timestamp_s - firstTimestamp;
                status = "loaded " + frames.Count + " frames";
            }
            else
            {
                status = "empty file";
                Debug.LogError("[AngryGroupmates] JSONL replay contains no valid snapshots.");
            }
        }

        /// <summary>
        /// Advances the recording by wall-clock time and applies the frame that
        /// matches the current timestamp. Identical indices are not re-applied.
        /// </summary>
        public bool TryGetPose(out PoseFrame frame)
        {
            frame = null;
            if (frames.Count == 0) return false;

            double elapsed = (Time.time - startTime) * playbackSpeed;
            int index;

            if (duration > 0f && frames.Count > 1)
            {
                // Timestamp-driven playback.
                if (loop)
                {
                    elapsed %= duration;
                }
                else
                {
                    elapsed = Math.Min(elapsed, duration);
                }

                index = 0;
                while (index + 1 < frames.Count
                       && frames[index + 1].timestamp_s - firstTimestamp <= elapsed)
                {
                    index++;
                }
            }
            else
            {
                // Degenerate recording: all timestamps equal, use a fixed rate.
                index = Mathf.Min((int)Math.Floor(elapsed * fallbackFps), frames.Count - 1);
            }

            // A loop wrap means the recorded events should fire again.
            if (loop && index < lastAppliedIndex)
            {
                adapter.ResetEventHistory();
            }

            if (index != lastAppliedIndex)
            {
                if (!adapter.Apply(frames[index], poseCamera, heroRoot))
                {
                    status = "invalid: " + adapter.LastError;
                    return false;
                }

                lastAppliedIndex = index;
                status = "replaying " + (index + 1) + "/" + frames.Count;
            }

            frame = adapter.Frame;
            return adapter.HasFrame;
        }

        /// <summary>Events discovered since the previous call (deduplicated).</summary>
        public List<SnapshotEvent> DrainEvents()
        {
            return adapter.DrainEvents();
        }
    }
}
