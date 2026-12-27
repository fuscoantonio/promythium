/* Plain words for capability names. Labels only, not the list of what exists
   (that comes from `admin/work`); a missing name falls back to the wire word. */

export const CAP_PLAIN: Record<string, string> = {
  transcription: "Transcribe speech",
  diarization: "Separate speakers",
  keyframes: "Take frames from video",
  faces: "Find faces in frames",
  face_vectors: "Recognise those faces",
  ocr: "Read text on screen",
  text_vectors: "Index speech for search",
  frame_vectors: "Index frames for search",
  analysis: "Summarise and label",
};
