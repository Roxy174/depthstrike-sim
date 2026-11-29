using UnityEngine;
using UnityEngine.Rendering;

namespace AngryGroupmates
{
    /// <summary>A first-person sleeve that bends continuously between its three world-space anchors.</summary>
    public sealed class ContinuousSleeve
    {
        private const int Sides = 24;
        private const int Rings = 11;
        private const float SleeveWidth = .72f;
        private const float CuffRadius = .032f;
        // The fallback keeps the same elbow and cuff anchors without the authored profile.
        private static readonly Vector2[] Sections = {
            new(.069f, .054f), new(.071f, .061f), new(.061f, .052f), new(.050f, .044f),
            new(.047f, .043f), new(.046f, .044f), new(.047f, .040f), new(.051f, .043f),
            new(.047f, .035f), new(.041f, .031f), new(.039f, .032f),
        };
        private static readonly Vector2[] Circle = BuildCircle();
        private static readonly int[] Triangles = BuildTriangles();

        private readonly Mesh mesh;
        private readonly Vector2[] profile;
        private readonly Material elbowFabric;
        private readonly Vector3[] vertices = new Vector3[(Rings + 3) * Sides + 3];
        private readonly Vector3[] centers = new Vector3[Rings];
        private Vector3 previousUpper;
        private Vector3 previousRight;

        [System.Serializable]
        private sealed class ArmProfile
        {
            public Vector2[] points;
        }

        public ContinuousSleeve(Transform parent, Material material, TextAsset authoredProfile = null)
        {
            if (authoredProfile != null)
            {
                var imported = JsonUtility.FromJson<ArmProfile>(authoredProfile.text);
                if (imported?.points?.Length == Rings * Sides)
                    profile = imported.points;
            }
            var holder = new GameObject("Continuous First Person Sleeve");
            Transform = holder.transform;
            Transform.SetParent(parent, false);
            var filter = holder.AddComponent<MeshFilter>();
            var renderer = holder.AddComponent<MeshRenderer>();
            renderer.shadowCastingMode = ShadowCastingMode.Off;
            renderer.receiveShadows = false;
            renderer.sharedMaterial = material;
            mesh = new Mesh { name = "Continuous First Person Sleeve" };
            mesh.MarkDynamic();
            mesh.vertices = vertices;
            // A single contrasting fabric panel marks the bend without changing the silhouette.
            const int at = 4 * Sides * 6;
            const int count = Sides * 6;
            int[] sleeve = new int[Triangles.Length - count];
            System.Array.Copy(Triangles, 0, sleeve, 0, at);
            System.Array.Copy(Triangles, at + count, sleeve, at, sleeve.Length - at);
            mesh.subMeshCount = 2;
            mesh.SetTriangles(sleeve, 0);
            mesh.SetTriangles(Triangles, at, count, 1);
            elbowFabric = new Material(material) { color = Color.Lerp(material.color, Color.white, .10f) };
            renderer.sharedMaterials = new[] { material, elbowFabric };
            filter.sharedMesh = mesh;
        }

        public Transform Transform { get; }
        public void Dispose() { Object.Destroy(mesh); Object.Destroy(elbowFabric); }

        public void Apply(Vector3 shoulder, Vector3 elbow, Transform glove)
        {
            Vector3 upper = elbow - shoulder;
            Vector3 cuffAxis = glove.up;
            Vector3 cuff = glove.position - cuffAxis * InterceptCameraView.FistToSleeveSeat;
            Vector3 lower = cuff - elbow;
            float rounding = Mathf.Min(.095f, .36f * Mathf.Min(upper.magnitude, lower.magnitude));
            Vector3 before = elbow - upper.normalized * rounding;
            Vector3 after = elbow + lower.normalized * rounding;
            centers[0] = shoulder;
            centers[1] = Vector3.Lerp(shoulder, before, .33f);
            centers[2] = Vector3.Lerp(shoulder, before, .67f);
            for (int i = 0; i < 5; i++)
            {
                float t = i / 4f;
                centers[3 + i] = Vector3.Lerp(Vector3.Lerp(before, elbow, t), Vector3.Lerp(elbow, after, t), t);
            }
            centers[8] = Vector3.Lerp(after, cuff, .55f);
            centers[9] = Vector3.Lerp(after, cuff, .87f);
            centers[10] = cuff;

            Matrix4x4 worldToSleeve = Transform.worldToLocalMatrix;
            Vector3 tangent = upper.normalized;
            // Transport the section along the arm so palm roll cannot twist the sleeve.
            Vector3 right = previousUpper.sqrMagnitude > .01f
                ? Quaternion.FromToRotation(previousUpper, tangent) * previousRight
                : Vector3.ProjectOnPlane(Vector3.right, tangent).normalized;
            if (right.sqrMagnitude < .01f) right = Vector3.ProjectOnPlane(Vector3.forward, tangent).normalized;
            previousUpper = tangent;
            previousRight = right;
            for (int ring = 0; ring < Rings - 1; ring++)
            {
                Vector3 nextTangent = (centers[Mathf.Min(Rings - 1, ring + 1)] -
                    centers[Mathf.Max(0, ring - 1)]).normalized;
                right = Quaternion.FromToRotation(tangent, nextTangent) * right;
                tangent = nextTangent;
                Vector3 normal = Vector3.Cross(tangent, right).normalized;
                for (int side = 0; side < Sides; side++)
                {
                    int index = ring * Sides + side;
                    Vector2 radial = profile != null ? profile[index] :
                        Vector2.Scale(Circle[side], Sections[ring]);
                    radial *= SleeveWidth;
                    Vector3 offset = right * radial.x + normal * radial.y;
                    Vector3 point = centers[ring] + offset;
                    if (ring >= Rings - 3)
                    {
                        // Keep the last forearm sections outside the glove, including when the wrist bends.
                        float clearance = .008f * (Rings - 1 - ring);
                        float penetration = Vector3.Dot(point - cuff, cuffAxis) + clearance;
                        point -= cuffAxis * Mathf.Max(0f, penetration);
                    }
                    vertices[index] = worldToSleeve.MultiplyPoint3x4(point);
                }
            }

            int frontStart = Rings * Sides;
            int backStart = frontStart + Sides;
            int shoulderStart = backStart + Sides;
            Vector3 cuffRight = Quaternion.FromToRotation(tangent, cuffAxis) * right;
            Vector3 cuffNormal = Vector3.Cross(cuffAxis, cuffRight).normalized;
            Vector3 join = shoulder - upper.normalized * .006f;
            Vector3 localShoulder = worldToSleeve.MultiplyPoint3x4(shoulder);
            Vector3 localJoin = worldToSleeve.MultiplyPoint3x4(join);
            for (int side = 0; side < Sides; side++)
            {
                Vector2 radial = Circle[side] * CuffRadius;
                Vector3 lip = cuff + cuffRight * radial.x + cuffNormal * radial.y;
                vertices[frontStart + side] = worldToSleeve.MultiplyPoint3x4(lip);
                vertices[backStart + side] = vertices[frontStart + side];
                vertices[frontStart - Sides + side] = vertices[frontStart + side];
                vertices[shoulderStart + side] = localJoin + (vertices[side] - localShoulder) * 1.05f;
            }
            vertices[vertices.Length - 3] = worldToSleeve.MultiplyPoint3x4(cuff);
            vertices[vertices.Length - 2] = vertices[vertices.Length - 3];
            vertices[vertices.Length - 1] = localJoin;
            mesh.vertices = vertices;
            mesh.RecalculateNormals();
            mesh.RecalculateBounds();
        }

        private static Vector2[] BuildCircle()
        {
            var circle = new Vector2[Sides];
            for (int i = 0; i < circle.Length; i++)
            {
                float angle = (2f * Mathf.PI / Sides) * i;
                circle[i] = new Vector2(Mathf.Cos(angle), Mathf.Sin(angle));
            }
            return circle;
        }

        private static int[] BuildTriangles()
        {
            var triangles = new int[(Rings * 6 + 9) * Sides];
            int face = 0;
            for (int ring = 0; ring < Rings - 1; ring++)
            {
                for (int side = 0; side < Sides; side++)
                {
                    int current = ring * Sides + side;
                    int next = ring * Sides + (side + 1) % Sides;
                    triangles[face++] = current;
                    triangles[face++] = next;
                    triangles[face++] = current + Sides;
                    triangles[face++] = next;
                    triangles[face++] = next + Sides;
                    triangles[face++] = current + Sides;
                }
            }
            int frontStart = Rings * Sides;
            int backStart = frontStart + Sides;
            int shoulderStart = backStart + Sides;
            int frontCenter = shoulderStart + Sides;
            for (int side = 0; side < Sides; side++)
            {
                int next = (side + 1) % Sides;
                triangles[face++] = frontCenter;
                triangles[face++] = frontStart + side;
                triangles[face++] = frontStart + next;
                triangles[face++] = frontCenter + 1;
                triangles[face++] = backStart + next;
                triangles[face++] = backStart + side;
                triangles[face++] = frontCenter + 2;
                triangles[face++] = shoulderStart + next;
                triangles[face++] = shoulderStart + side;
                triangles[face++] = shoulderStart + side;
                triangles[face++] = shoulderStart + next;
                triangles[face++] = side;
                triangles[face++] = shoulderStart + next;
                triangles[face++] = next;
                triangles[face++] = side;
            }
            return triangles;
        }
    }
}
