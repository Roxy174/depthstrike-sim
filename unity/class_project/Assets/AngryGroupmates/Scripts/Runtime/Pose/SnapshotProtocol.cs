using UnityEngine;

namespace AngryGroupmates
{
    /// <summary>
    /// Shared constants and coordinate conversion for the Python -> Unity
    /// snapshot stream. Keep this file in sync with the reference exporter and
    /// depthstrike-art/docs/SNAPSHOT_PROTOCOL.md.
    /// </summary>
    public static class SnapshotProtocol
    {
        public const int SchemaVersion = 2;
        public const string UnitMeters = "m";
        public const string CameraCoordinates = "camera_x_right_y_down_z_forward";
        public const string EvidenceSynthetic = "synthetic";
        public const string EvidenceRecorded = "recorded";

        public static int LocalPort(int defaultPort, int offset)
        {
            string value = System.Environment.GetEnvironmentVariable("DEPTHSTRIKE_UNITY_PORT");
            return int.TryParse(value, System.Globalization.NumberStyles.None,
                System.Globalization.CultureInfo.InvariantCulture, out int port) && port >= 1024 && port <= 65534
                ? port + offset : defaultPort;
        }

        /// <summary>
        /// Rejects snapshots that do not match the agreed schema. The doc is
        /// explicit: never guess fields or keep rendering an incompatible stream.
        /// </summary>
        public static bool TryValidate(PoseSnapshotDto snapshot, out string error)
        {
            if (snapshot == null)
            {
                error = "snapshot is null";
                return false;
            }

            if (snapshot.schema_version != SchemaVersion)
            {
                error = $"schema_version {snapshot.schema_version} != {SchemaVersion}";
                return false;
            }

            if (snapshot.unit != UnitMeters)
            {
                error = $"unit '{snapshot.unit}' != '{UnitMeters}'";
                return false;
            }

            if (snapshot.coordinates != CameraCoordinates)
            {
                error = $"coordinates '{snapshot.coordinates}' != '{CameraCoordinates}'";
                return false;
            }

            if (string.IsNullOrEmpty(snapshot.evidence))
            {
                error = "evidence is missing";
                return false;
            }

            if (snapshot.frame_id < 0)
            {
                error = $"frame_id {snapshot.frame_id} is negative";
                return false;
            }

            error = null;
            return true;
        }

        /// <summary>
        /// Converts one OpenCV camera-space point to Unity world space:
        /// flip Y (down -> up), then apply the capture camera's transform.
        /// </summary>
        public static Vector3 ToWorld(float[] position, Transform poseCamera)
        {
            Vector3 unityCamera = new Vector3(position[0], -position[1], position[2]);
            return poseCamera.TransformPoint(unityCamera);
        }

        /// <summary>
        /// Converts one OpenCV camera-space point into the hero root's local
        /// space, which is the space PoseFrame uses.
        /// </summary>
        public static Vector3 ToHeroLocal(float[] position, Transform poseCamera, Transform heroRoot)
        {
            return heroRoot.InverseTransformPoint(ToWorld(position, poseCamera));
        }

        /// <summary>True when a JSON position array has the expected three components.</summary>
        public static bool IsVector3(float[] values)
        {
            return values != null && values.Length >= 3;
        }
    }
}
