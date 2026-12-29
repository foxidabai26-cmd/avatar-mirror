# Avatar Mirror (PWA)

Upload a full-body photo, then let the person in that photo follow your live body pose through your phone camera.
Everything runs locally in the browser (MediaPipe Pose + Selfie Multiclass segmentation + TPS image warp).
Open `index.html` via HTTPS (GitHub Pages). On first load tap "上传/更换照片", then "开启摄像头".
Requires a phone with a front camera and a modern browser (Chrome / Safari with WebGL + WASM).

Third-party: MediaPipe Tasks Vision (Apache-2.0), pose_landmarker_lite & selfie_multiclass_256x256 models from Google MediaPipe.
