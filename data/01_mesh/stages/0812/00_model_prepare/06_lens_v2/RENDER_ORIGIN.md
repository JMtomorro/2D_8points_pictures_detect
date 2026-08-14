# 图片来源说明

## 确定为三维模型渲染的图片

- 本目录 `05_result/model_renders/MODEL_RENDER_*.png`：全部由 Blender 回导 `action4_photoreal_0812_lens_v2_screen_on.glb` 后从不同相机方向渲染。
- 本目录 `05_result/MODEL_RENDER_contact_sheet_lens_v2.jpg`：仅由上述模型渲染 PNG 拼接。
- 上一级 `05_result/angles/*.png`：全部由 Blender 回导原 0812 GLB 后渲染。
- 上一级 `05_result/action4_photoreal_0812_contact_sheet.jpg`：仅由上一级十张模型渲染图拼接。

每张新版 PNG 的文件名带 `MODEL_RENDER`。`MODEL_RENDER_manifest.json` 记录了 GLB SHA-256、Blender 版本、相机方向和声明，可验证它们不是直接复制的产品照片。

## 图中哪些局部来自二维参考

亮屏模型的前后屏幕矩形使用产品图裁剪作为屏幕材质；机身轮廓、镜头、按键、透视、遮挡、光照和整张图像均来自三维场景渲染。`00_source_refs` 与 `02_textures` 是输入/材质，不是验收截图。
