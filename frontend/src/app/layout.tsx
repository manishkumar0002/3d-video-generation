import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "SpaceFrame Studio | 3D Shadow-Box Product Renderer",
  description:
    "Batch-generate consistent 3D Space Frame depth-illusion images & looping signage videos for Android digital displays.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased selection:bg-amber-400/30 selection:text-amber-100">
        {children}
      </body>
    </html>
  );
}

