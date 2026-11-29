using UnityEditor;
using UnityEngine;

namespace AngryGroupmates.EditorTools
{
    /// <summary>
    /// Converts model-imported Standard materials to URP/Lit in place. Unity's
    /// OBJ/FBX importer still creates Built-in Standard materials even in a URP
    /// project; left alone they render magenta.
    /// </summary>
    public static class ArtMaterialFixer
    {
        private const string Root = "Assets/AngryGroupmates";
        private const string UrpLitName = "Universal Render Pipeline/Lit";

        /// <summary>
        /// Finds every Standard material under the AngryGroupmates folder and
        /// swaps it to URP/Lit, copying the color, texture and smoothness.
        /// </summary>
        [MenuItem("Tools/Angry Groupmates/Fix Materials To URP", priority = 20)]
        public static void FixAll()
        {
            Shader urpLit = Shader.Find(UrpLitName);
            if (urpLit == null)
            {
                Debug.LogError("[AngryGroupmates] URP/Lit shader not found. Is the URP package installed?");
                return;
            }

            string[] guids = AssetDatabase.FindAssets("t:Material", new[] { Root });
            int converted = 0;
            foreach (string guid in guids)
            {
                string path = AssetDatabase.GUIDToAssetPath(guid);
                Material material = AssetDatabase.LoadAssetAtPath<Material>(path);
                if (material == null || material.shader == null) continue;
                if (material.shader == urpLit) continue;

                // Only the built-in Standard shader needs conversion. Materials
                // already using a URP shader (e.g. the gallery ground) are skipped.
                if (material.shader.name != "Standard") continue;

                Color baseColor = material.HasProperty("_Color") ? material.GetColor("_Color") : Color.white;
                Texture mainTexture = material.HasProperty("_MainTex") ? material.GetTexture("_MainTex") : null;
                float smoothness = material.HasProperty("_Glossiness") ? material.GetFloat("_Glossiness") : 0.2f;
                float metallic = material.HasProperty("_Metallic") ? material.GetFloat("_Metallic") : 0f;

                // Swap the shader first, then copy the Standard properties into
                // their URP equivalents. Kd values were already converted to the
                // material's linear color by the model importer, so the color is
                // copied as-is.
                material.shader = urpLit;
                material.SetColor("_BaseColor", baseColor);
                if (mainTexture != null) material.SetTexture("_BaseMap", mainTexture);
                material.SetFloat("_Smoothness", Mathf.Clamp(smoothness, 0.1f, 0.3f));
                material.SetFloat("_Metallic", metallic);
                EditorUtility.SetDirty(material);
                converted++;
            }

            AssetDatabase.SaveAssets();
            Debug.Log($"[AngryGroupmates] Converted {converted} Standard material(s) to URP/Lit.");
        }
    }
}
