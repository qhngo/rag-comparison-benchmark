import { NavLink, Outlet } from "react-router-dom";
import SystemStatusBadge from "../SystemStatusBadge/SystemStatusBadge";
import type { SystemStatus } from "../../types";
import styles from "./NavigationShell.module.css";

interface Props {
  systemStatus: SystemStatus;
}

export default function NavigationShell({ systemStatus }: Props) {
  const navClass = ({ isActive }: { isActive: boolean }) =>
    isActive ? `${styles.tab} ${styles.tabActive}` : styles.tab;

  return (
    <>
      <nav className={styles.nav}>
        <div className={styles.inner}>
          <div className={styles.brand}>
            <svg width="28" height="28" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
              <defs>
                <linearGradient id="brandGrad" x1="0" y1="0" x2="28" y2="28" gradientUnits="userSpaceOnUse">
                  <stop offset="0%" stopColor="#6366f1" />
                  <stop offset="100%" stopColor="#a855f7" />
                </linearGradient>
              </defs>
              <rect width="28" height="28" rx="6" fill="url(#brandGrad)" />
              <line x1="14" y1="8" x2="8" y2="20" stroke="white" strokeWidth="1.5" strokeOpacity="0.7" />
              <line x1="14" y1="8" x2="20" y2="20" stroke="white" strokeWidth="1.5" strokeOpacity="0.7" />
              <line x1="8" y1="20" x2="20" y2="20" stroke="white" strokeWidth="1.5" strokeOpacity="0.7" />
              <circle cx="14" cy="8" r="2.5" fill="white" />
              <circle cx="8" cy="20" r="2.5" fill="white" />
              <circle cx="20" cy="20" r="2.5" fill="white" />
            </svg>
            <span className={styles.brandName}>RAG Bench</span>
          </div>
          <div className={styles.tabs}>
            <NavLink to="/upload" className={navClass}>Upload</NavLink>
            <NavLink to="/knowledge-base" className={navClass}>Knowledge Base</NavLink>
            <NavLink to="/metrics" className={navClass}>Metrics</NavLink>
          </div>
          <SystemStatusBadge status={systemStatus} />
        </div>
      </nav>
      <main className={styles.main}>
        <Outlet />
      </main>
    </>
  );
}
