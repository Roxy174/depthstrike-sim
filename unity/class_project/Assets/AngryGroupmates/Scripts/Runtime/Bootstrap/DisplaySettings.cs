using UnityEngine;

namespace AngryGroupmates
{
    /// <summary>
    /// Locks the demo to 1080p60. VSync is disabled because the class machine's
    /// monitor may run at 60 Hz anyway, and an explicit target rate makes frame
    /// pacing predictable during the demonstration.
    /// </summary>
    public sealed class DisplaySettings : MonoBehaviour
    {
        [Tooltip("Target frames per second for the standalone build.")]
        public int targetFrameRate = 60;

        private void Awake()
        {
            QualitySettings.vSyncCount = 0;
            Application.targetFrameRate = targetFrameRate;
        }
    }
}
