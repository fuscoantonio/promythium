/* Line icons for the rail. Drawn here, not imported: no CDN is reachable under
   the console's CSP. Keep one geometry: 24-unit box, 1.75 stroke, round caps,
   every shape inset to a 3-unit margin. */

type Props = { size?: number; className?: string };

function Svg({ size = 18, className, children }: Props & { children: React.ReactNode }) {
  return (
    <svg
      width={size} height={size} viewBox="0 0 24 24" fill="none"
      stroke="currentColor" strokeWidth={1.75}
      strokeLinecap="round" strokeLinejoin="round"
      className={className} aria-hidden="true" focusable="false"
    >{children}</svg>
  );
}

export const IconReview = (p: Props) => (
  <Svg {...p}>
    <path d="M9 4h6a1 1 0 0 1 1 1v1H8V5a1 1 0 0 1 1-1Z" />
    <path d="M16 6h2a1 1 0 0 1 1 1v12a1 1 0 0 1-1 1H6a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h2" />
    <path d="m9 13 2 2 4-4" />
  </Svg>
);

export const IconContent = (p: Props) => (
  <Svg {...p}>
    <rect x="3" y="4" width="18" height="12" rx="1.5" />
    <path d="M3 9h18M9 4v12" />
    <path d="M6 19h12" />
  </Svg>
);

export const IconPeople = (p: Props) => (
  <Svg {...p}>
    <circle cx="9.5" cy="8" r="3" />
    <path d="M3.5 20a6 6 0 0 1 12 0" />
    <path d="M16 5.5a3 3 0 0 1 0 5.8" />
    <path d="M17.5 14.4A6 6 0 0 1 20.5 20" />
  </Svg>
);

export const IconProcessing = (p: Props) => (
  <Svg {...p}>
    <circle cx="12" cy="12" r="8.5" />
    <path d="M12 7.5V12l3 2" />
  </Svg>
);

export const IconCoverage = (p: Props) => (
  <Svg {...p}>
    <circle cx="12" cy="12" r="8.5" />
    <path d="M12 3.5a8.5 8.5 0 0 1 8.5 8.5H12Z" fill="currentColor" stroke="none" />
  </Svg>
);

export const IconWorkspaces = (p: Props) => (
  <Svg {...p}>
    <rect x="3.5" y="3.5" width="7" height="7" rx="1.25" />
    <rect x="13.5" y="3.5" width="7" height="7" rx="1.25" />
    <rect x="3.5" y="13.5" width="7" height="7" rx="1.25" />
    <rect x="13.5" y="13.5" width="7" height="7" rx="1.25" />
  </Svg>
);

export const IconUpload = (p: Props) => (
  <Svg {...p}>
    <path d="M12 15.5V4m0 0L8 8m4-4 4 4" />
    <path d="M4 15v3.5a1.5 1.5 0 0 0 1.5 1.5h13a1.5 1.5 0 0 0 1.5-1.5V15" />
  </Svg>
);

export const IconLink = (p: Props) => (
  <Svg {...p}>
    <path d="M10 13.5a4 4 0 0 0 5.7.3l2.6-2.6a4 4 0 1 0-5.7-5.7l-1.5 1.5" />
    <path d="M14 10.5a4 4 0 0 0-5.7-.3l-2.6 2.6a4 4 0 1 0 5.7 5.7l1.5-1.5" />
  </Svg>
);
