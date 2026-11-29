using System;
using UnityEngine;

namespace AngryGroupmates
{
    /// <summary>
    /// Maps a wire "kind" string (red_bird, tnt, ...) to the prefab that renders
    /// it. The mapping lives in the scene, assigned by the P4 editor builder, so
    /// Python never needs to know Unity asset paths.
    /// </summary>
    [Serializable]
    public sealed class KindPrefab
    {
        [Tooltip("Wire value from snapshot projectiles[].kind.")]
        public string kind;

        [Tooltip("Prefab instantiated for that kind.")]
        public GameObject prefab;
    }
}
