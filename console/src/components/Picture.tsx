import { useEffect, useRef, useState } from "react";
import type { ComponentProps } from "react";
import { picture } from "../lib/api";

/** Holds the image's box while the picture is on its way. */
const BLANK = "data:image/gif;base64,R0lGODlhAQABAAAAACH5BAEKAAEALAAAAAABAAEAAAICTAEAOw==";

/** A picture the service may only show to the token, which an image's address
 *  cannot carry. Fetched when it comes near the screen, as `loading="lazy"`
 *  would. An absolute address is a public bucket's and loads by itself. */
export default function Picture({ src, ...img }:
    Omit<ComponentProps<"img">, "src" | "ref" | "loading"> & { src: string }) {
  const direct = !src.startsWith("/");
  const ref = useRef<HTMLImageElement>(null);
  // `at: null` is a picture that could not be read: no src, so its alt shows
  const [got, setGot] = useState<{ src: string; at: string | null } | null>(null);

  useEffect(() => {
    const el = ref.current;
    if (direct || !el) return;
    const stop = new AbortController();
    let blob: string | null = null;
    const seen = new IntersectionObserver((entries) => {
      if (!entries.some((e) => e.isIntersecting)) return;
      seen.disconnect();
      picture(src, stop.signal).then((p) => {
        if (stop.signal.aborted) return;
        const at = typeof p === "string" ? p : (blob = URL.createObjectURL(p));
        setGot({ src, at });
      }).catch(() => { if (!stop.signal.aborted) setGot({ src, at: null }); });
    }, { rootMargin: "300px" });
    seen.observe(el);
    return () => {
      seen.disconnect();
      stop.abort();
      if (blob) URL.revokeObjectURL(blob);
      setGot(null);
    };
  }, [src, direct]);

  const at = direct ? src : got?.src === src ? got.at ?? undefined : BLANK;
  return <img {...img} ref={ref} src={at} loading={direct ? "lazy" : undefined} />;
}
