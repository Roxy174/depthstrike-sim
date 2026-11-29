using System.IO;
using UnityEditor;
using UnityEngine;

namespace AngryGroupmates.EditorTools
{
    /// <summary>
    /// Builds the runtime prefabs for birds, TNT, feathers, character parts and
    /// props. Each prefab has an empty root at the pivot documented in
    /// docs/UNITY_IMPORT.md, with the imported mesh as a child.
    /// </summary>
    public static class ArtPrefabBuilder
    {
        private const string Root = "Assets/AngryGroupmates";
        private const string ModelRoot = Root + "/Models";
        private const string PrefabRoot = Root + "/Prefabs";
        private const string MaterialRoot = Root + "/Materials";

        /// <summary>One prefab definition: source model, output path and child offset.</summary>
        private sealed class PrefabSpec
        {
            public string ModelPath;
            public string PrefabPath;
            public float ChildY;
        }

        /// <summary>
        /// Builds every art prefab plus the five feather color variants. Safe to
        /// rerun; existing prefab and material files are overwritten in place.
        /// </summary>
        [MenuItem("Tools/Angry Groupmates/Rebuild Prefabs", priority = 21)]
        public static void BuildAll()
        {
            EnsureFolder(PrefabRoot + "/Birds");
            EnsureFolder(PrefabRoot + "/Bombs");
            EnsureFolder(PrefabRoot + "/Character");
            EnsureFolder(PrefabRoot + "/Fx");
            EnsureFolder(PrefabRoot + "/Props");
            EnsureFolder(MaterialRoot + "/Feathers");

            PrefabSpec[] specs =
            {
                // Birds use their body center as the runtime pivot.
                new PrefabSpec { ModelPath = ModelRoot + "/Birds/red/red_bird.obj",
                                 PrefabPath = PrefabRoot + "/Birds/RedBird.prefab", ChildY = 0f },
                new PrefabSpec { ModelPath = ModelRoot + "/Birds/yellow/yellow_bird.obj",
                                 PrefabPath = PrefabRoot + "/Birds/YellowBird.prefab", ChildY = 0f },
                new PrefabSpec { ModelPath = ModelRoot + "/Birds/black/black_bird.obj",
                                 PrefabPath = PrefabRoot + "/Birds/BlackBird.prefab", ChildY = 0f },
                new PrefabSpec { ModelPath = ModelRoot + "/Birds/blue/blue_bird.obj",
                                 PrefabPath = PrefabRoot + "/Birds/BlueBird.prefab", ChildY = 0f },

                // The TNT mesh is modeled around its box center; shift it up so
                // the prefab root sits on the bottom face at y = 0.
                new PrefabSpec { ModelPath = ModelRoot + "/Bombs/tnt_crate/tnt_crate.obj",
                                 PrefabPath = PrefabRoot + "/Bombs/TNT.prefab", ChildY = 0.28f },

                // Character parts keep the pivots documented in the art guide.
                new PrefabSpec { ModelPath = ModelRoot + "/Character/pig_head/pig_head.obj",
                                 PrefabPath = PrefabRoot + "/Character/PigHead.prefab", ChildY = 0f },
                new PrefabSpec { ModelPath = ModelRoot + "/Character/cape/cape.obj",
                                 PrefabPath = PrefabRoot + "/Character/Cape.prefab", ChildY = 0f },
                new PrefabSpec { ModelPath = ModelRoot + "/Character/gloves/glove_left.obj",
                                 PrefabPath = PrefabRoot + "/Character/GloveLeft.prefab", ChildY = 0f },
                new PrefabSpec { ModelPath = ModelRoot + "/Character/gloves/glove_right.obj",
                                 PrefabPath = PrefabRoot + "/Character/GloveRight.prefab", ChildY = 0f },

                // The boot origin is the ankle joint, so no pivot shift is needed.
                // Left and right share one mesh: the boot is symmetric across X.
                new PrefabSpec { ModelPath = ModelRoot + "/Character/boots/boot.obj",
                                 PrefabPath = PrefabRoot + "/Character/Boot.prefab", ChildY = 0f },

                // Props are modeled with their origin on the ground.
                new PrefabSpec { ModelPath = ModelRoot + "/Props/fence/fence.obj",
                                 PrefabPath = PrefabRoot + "/Props/Fence.prefab", ChildY = 0f },
                new PrefabSpec { ModelPath = ModelRoot + "/Props/egg/egg.obj",
                                 PrefabPath = PrefabRoot + "/Props/Egg.prefab", ChildY = 0f },
                new PrefabSpec { ModelPath = ModelRoot + "/Props/slingshot/slingshot.obj",
                                 PrefabPath = PrefabRoot + "/Props/Slingshot.prefab", ChildY = 0f },
            };

            int built = 0;
            foreach (PrefabSpec spec in specs)
            {
                if (BuildOne(spec.ModelPath, spec.PrefabPath, spec.ChildY)) built++;
            }

            // The feather mesh has no UVs and one white material. Build five
            // material variants and one prefab per bird color so the VFX can pick
            // a color without touching the mesh at runtime.
            Material featherWhite = CreateFeatherMaterial("FeatherWhite", FindBaseColor("feather_white", new Color(0.956f, 0.945f, 0.910f)));
            Material featherRed = CreateFeatherMaterial("FeatherRed", FindBaseColor("body_red", new Color(0.851f, 0.169f, 0.129f)));
            Material featherYellow = CreateFeatherMaterial("FeatherYellow", FindBaseColor("body_yellow", new Color(0.980f, 0.800f, 0.200f)));
            Material featherBlack = CreateFeatherMaterial("FeatherBlack", FindBaseColor("body_black", new Color(0.100f, 0.100f, 0.100f)));
            Material featherBlue = CreateFeatherMaterial("FeatherBlue", FindBaseColor("body_blue", new Color(0.220f, 0.550f, 0.900f)));

            string featherModel = ModelRoot + "/Fx/feather/feather.obj";
            if (BuildFeather(featherModel, PrefabRoot + "/Fx/FeatherWhite.prefab", featherWhite)) built++;
            if (BuildFeather(featherModel, PrefabRoot + "/Fx/FeatherRed.prefab", featherRed)) built++;
            if (BuildFeather(featherModel, PrefabRoot + "/Fx/FeatherYellow.prefab", featherYellow)) built++;
            if (BuildFeather(featherModel, PrefabRoot + "/Fx/FeatherBlack.prefab", featherBlack)) built++;
            if (BuildFeather(featherModel, PrefabRoot + "/Fx/FeatherBlue.prefab", featherBlue)) built++;

            AssetDatabase.SaveAssets();
            Debug.Log($"[AngryGroupmates] Built {built} prefab(s) under {PrefabRoot}.");
        }

        /// <summary>Creates one prefab from an imported model and a pivot offset.</summary>
        private static bool BuildOne(string modelPath, string prefabPath, float childY)
        {
            GameObject model = AssetDatabase.LoadAssetAtPath<GameObject>(modelPath);
            if (model == null)
            {
                Debug.LogError($"[AngryGroupmates] Model not found: {modelPath}");
                return false;
            }

            // The root is an empty transform at the documented pivot. The mesh
            // child carries the vertical offset so the root stays at zero.
            GameObject instance = Object.Instantiate(model);
            instance.name = Path.GetFileNameWithoutExtension(modelPath);
            GameObject root = new GameObject(Path.GetFileNameWithoutExtension(prefabPath));
            instance.transform.SetParent(root.transform, false);
            instance.transform.localPosition = new Vector3(0f, childY, 0f);

            PrefabUtility.SaveAsPrefabAsset(root, prefabPath);
            Object.DestroyImmediate(root);
            return true;
        }

        /// <summary>Creates a feather prefab with one color material assigned to every renderer.</summary>
        private static bool BuildFeather(string modelPath, string prefabPath, Material material)
        {
            if (material == null) return false;

            GameObject model = AssetDatabase.LoadAssetAtPath<GameObject>(modelPath);
            if (model == null)
            {
                Debug.LogError($"[AngryGroupmates] Feather model not found: {modelPath}");
                return false;
            }

            GameObject instance = Object.Instantiate(model);
            instance.name = "FeatherMesh";
            GameObject root = new GameObject(Path.GetFileNameWithoutExtension(prefabPath));
            instance.transform.SetParent(root.transform, false);

            // The feather OBJ is a single mesh with no UVs; assigning the shared
            // tinted material is the only color control we have.
            foreach (Renderer renderer in instance.GetComponentsInChildren<Renderer>(true))
            {
                renderer.sharedMaterial = material;
            }

            PrefabUtility.SaveAsPrefabAsset(root, prefabPath);
            Object.DestroyImmediate(root);
            return true;
        }

        /// <summary>Creates or updates a URP/Lit feather material with a flat color.</summary>
        private static Material CreateFeatherMaterial(string name, Color color)
        {
            Shader urpLit = Shader.Find("Universal Render Pipeline/Lit");
            if (urpLit == null)
            {
                Debug.LogError("[AngryGroupmates] URP/Lit shader not found; cannot create feather materials.");
                return null;
            }

            string path = MaterialRoot + "/Feathers/" + name + ".mat";
            Material material = AssetDatabase.LoadAssetAtPath<Material>(path);
            if (material == null)
            {
                material = new Material(urpLit);
                AssetDatabase.CreateAsset(material, path);
            }
            material.shader = urpLit;
            material.SetColor("_BaseColor", color);
            material.SetFloat("_Smoothness", 0.15f);
            material.SetFloat("_Metallic", 0f);
            EditorUtility.SetDirty(material);
            return material;
        }

        /// <summary>Looks up a converted bird material by name and returns its base color.</summary>
        private static Color FindBaseColor(string materialName, Color fallback)
        {
            string[] guids = AssetDatabase.FindAssets("t:Material", new[] { Root });
            foreach (string guid in guids)
            {
                Material material = AssetDatabase.LoadAssetAtPath<Material>(AssetDatabase.GUIDToAssetPath(guid));
                if (material != null && material.name == materialName)
                {
                    return material.HasProperty("_BaseColor") ? material.GetColor("_BaseColor") : fallback;
                }
            }
            return fallback;
        }

        /// <summary>Recursively creates a folder in the asset database.</summary>
        private static void EnsureFolder(string path)
        {
            if (AssetDatabase.IsValidFolder(path)) return;
            string parent = Path.GetDirectoryName(path)?.Replace('\\', '/');
            if (string.IsNullOrEmpty(parent)) return;
            EnsureFolder(parent);
            AssetDatabase.CreateFolder(parent, Path.GetFileName(path));
        }
    }
}
