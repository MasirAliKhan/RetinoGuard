import { useCallback, useRef, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { Upload, ImagePlus, Loader2, X } from "lucide-react";
import { toast } from "sonner";
import { api } from "@/lib/api";
import { useAnalysisStore } from "@/stores/analysis-store";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

const ACCEPT = ["image/png", "image/jpeg", "image/webp", "image/bmp", "image/tiff"];
const MAX_MB = 10;

function fileToDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result as string);
    r.onerror = reject;
    r.readAsDataURL(file);
  });
}

export function ImageUploadDropzone() {
  const inputRef = useRef<HTMLInputElement>(null);
  const [drag, setDrag] = useState(false);
  const setUpload = useAnalysisStore((s) => s.setUpload);
  const clearUpload = useAnalysisStore((s) => s.clearUpload);
  const previewDataUrl = useAnalysisStore((s) => s.previewDataUrl);
  const filename = useAnalysisStore((s) => s.filename);

  const upload = useMutation({
    mutationFn: async (file: File) => {
      const previewDataUrl = await fileToDataUrl(file);
      const res = await api.uploadImage(file);
      return { ...res, previewDataUrl };
    },
    onSuccess: (r) =>
      setUpload({ uploadId: r.upload_id, filename: r.filename, previewDataUrl: r.previewDataUrl }),
    onError: (e: Error) => toast.error(e.message || "Upload failed"),
  });

  const onFiles = useCallback(
    (files: FileList | null) => {
      const file = files?.[0];
      if (!file) return;
      if (!ACCEPT.includes(file.type)) {
        toast.error("Unsupported file type. Use PNG, JPG, WEBP, BMP or TIFF.");
        return;
      }
      if (file.size > MAX_MB * 1024 * 1024) {
        toast.error(`File too large. Max ${MAX_MB}MB.`);
        return;
      }
      upload.mutate(file);
    },
    [upload],
  );

  if (previewDataUrl) {
    return (
      <div className="glass overflow-hidden">
        <div className="relative">
          <img
            src={previewDataUrl}
            alt={filename ?? "Uploaded fundus"}
            className="w-full h-64 sm:h-80 object-contain bg-black/30"
          />
          <button
            type="button"
            onClick={clearUpload}
            className="absolute top-3 right-3 p-2 rounded-full bg-black/50 hover:bg-black/70 text-white"
            aria-label="Remove image"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
        <div className="flex items-center justify-between gap-2 px-4 py-3 border-t border-white/10">
          <div className="min-w-0">
            <p className="text-sm truncate">{filename}</p>
            <p className="text-xs text-muted-foreground">Ready for inference</p>
          </div>
          <Button variant="glass" size="sm" onClick={() => inputRef.current?.click()}>
            <ImagePlus className="h-4 w-4" /> Replace
          </Button>
          <input
            ref={inputRef}
            type="file"
            accept={ACCEPT.join(",")}
            className="hidden"
            onChange={(e) => onFiles(e.target.files)}
          />
        </div>
      </div>
    );
  }

  return (
    <div
      className={cn(
        "glass relative flex flex-col items-center justify-center gap-3 p-10 text-center cursor-pointer transition",
        "border-dashed",
        drag && "ring-2 ring-primary/60 bg-primary/5",
      )}
      onClick={() => inputRef.current?.click()}
      onDragOver={(e) => {
        e.preventDefault();
        setDrag(true);
      }}
      onDragLeave={() => setDrag(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDrag(false);
        onFiles(e.dataTransfer.files);
      }}
      role="button"
      tabIndex={0}
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") inputRef.current?.click();
      }}
      aria-label="Upload retinal fundus image"
    >
      <div className="grid place-items-center h-14 w-14 rounded-2xl bg-primary/15 ring-1 ring-primary/30">
        {upload.isPending ? (
          <Loader2 className="h-6 w-6 text-primary animate-spin" />
        ) : (
          <Upload className="h-6 w-6 text-primary" />
        )}
      </div>
      <div>
        <p className="font-medium">
          {upload.isPending ? "Uploading…" : "Drop fundus image or click to browse"}
        </p>
        <p className="text-xs text-muted-foreground mt-1">PNG, JPG, WEBP, BMP, TIFF · up to {MAX_MB}MB</p>
      </div>
      <input
        ref={inputRef}
        type="file"
        accept={ACCEPT.join(",")}
        className="hidden"
        onChange={(e) => onFiles(e.target.files)}
      />
    </div>
  );
}
