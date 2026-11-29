using System.Collections.Generic;
using UnityEngine;

namespace AngryGroupmates
{
    /// <summary>
    /// A burst of 3D feathers thrown outward from a hit point. Velocities and
    /// gravity are integrated by hand (no Rigidbody), so the burst is purely
    /// cosmetic and cannot interact with anything.
    /// </summary>
    public sealed class FeatherBurstFx : MonoBehaviour
    {
        // One flying feather. Keeping the data in a struct avoids a component
        // per feather while still allowing independent motion.
        private struct Piece
        {
            public GameObject Object;
            public Transform Transform;
            public Vector3 Velocity;
            public Vector3 AngularVelocity;
            public Vector3 BaseScale;
            public float Age;
            public float Lifetime;
        }

        private readonly List<Piece> pieces = new List<Piece>();
        private float maxLifetime;

        /// <summary>
        /// Spawns a burst at <paramref name="position"/>. The feather prefab
        /// decides the color (per bird kind); a null prefab means no FX.
        /// </summary>
        public static void Spawn(GameObject featherPrefab, Vector3 position, int count)
        {
            if (featherPrefab == null || count <= 0) return;

            GameObject root = new GameObject("Feather Burst");
            root.transform.position = position;
            FeatherBurstFx burst = root.AddComponent<FeatherBurstFx>();
            burst.Build(featherPrefab, count);
        }

        /// <summary>Creates the individual feathers with random outward motion.</summary>
        private void Build(GameObject featherPrefab, int count)
        {
            for (int i = 0; i < count; i++)
            {
                GameObject feather = Instantiate(featherPrefab, transform);
                feather.name = "Feather";

                // Start slightly apart so they do not all overlap at the origin.
                feather.transform.position = transform.position + Random.insideUnitSphere * 0.12f;
                feather.transform.rotation = Random.rotation;

                float scale = Random.Range(0.9f, 1.5f);
                feather.transform.localScale = Vector3.one * scale;

                Piece piece = new Piece
                {
                    Object = feather,
                    Transform = feather.transform,
                    // Mostly outward and upward, like a bird breaking apart.
                    Velocity = new Vector3(Random.Range(-1.7f, 1.7f), Random.Range(0.9f, 2.4f), Random.Range(-1.3f, 1.7f)),
                    AngularVelocity = Random.insideUnitSphere * 420f,
                    BaseScale = Vector3.one * scale,
                    Age = 0f,
                    Lifetime = Random.Range(0.9f, 1.4f)
                };
                pieces.Add(piece);
                maxLifetime = Mathf.Max(maxLifetime, piece.Lifetime);
            }
        }

        private void Update()
        {
            // Scaled time: during the hitstop the feathers freeze in place, which
            // makes the impact frame read clearly.
            float deltaTime = Time.deltaTime;

            for (int i = 0; i < pieces.Count; i++)
            {
                Piece piece = pieces[i];
                piece.Age += deltaTime;

                if (piece.Age >= piece.Lifetime)
                {
                    // Hide each feather at its own lifetime instead of waiting for
                    // the longest one to finish.
                    if (piece.Object != null && piece.Object.activeSelf)
                    {
                        piece.Object.SetActive(false);
                    }
                    pieces[i] = piece;
                    continue;
                }

                // Simple gravity and drag-free ballistic motion.
                piece.Velocity += Vector3.down * (6f * deltaTime);
                piece.Transform.position += piece.Velocity * deltaTime;
                piece.Transform.Rotate(piece.AngularVelocity * deltaTime, Space.Self);

                // Shrink over the last 0.25 s so feathers do not vanish abruptly.
                float remaining = piece.Lifetime - piece.Age;
                float shrink = remaining < 0.25f ? Mathf.Clamp01(remaining / 0.25f) : 1f;
                piece.Transform.localScale = piece.BaseScale * shrink;

                pieces[i] = piece;
            }

            if (maxLifetime > 0f)
            {
                // The burst root can go away once every feather is hidden.
                bool anyAlive = false;
                for (int i = 0; i < pieces.Count; i++)
                {
                    if (pieces[i].Age < pieces[i].Lifetime)
                    {
                        anyAlive = true;
                        break;
                    }
                }
                if (!anyAlive) Destroy(gameObject);
            }
        }
    }
}
