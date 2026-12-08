import React, { useCallback } from "react";
import { Moon, Sun } from "lucide-react";
import { motion } from "framer-motion";
import { useTheme } from "@/contexts/ThemeContext";
import { Button } from "@/components/ui/button";

interface ThemeToggleProps {
  showLabel?: boolean;
  className?: string;
}

/**
 * Animated theme toggle button with sun/moon icon rotation.
 */
const ThemeToggle = React.memo(function ThemeToggle({
  showLabel = false,
  className = "",
}: ThemeToggleProps) {
  const { theme, toggleTheme } = useTheme();

  const handleToggle = useCallback(() => {
    toggleTheme();
  }, [toggleTheme]);

  return (
    <Button
      variant="ghost"
      size={showLabel ? "default" : "icon"}
      onClick={handleToggle}
      className={`relative ${className}`}
      aria-label={`Switch to ${theme === "light" ? "dark" : "light"} mode`}
    >
      <motion.div
        initial={false}
        animate={{ rotate: theme === "dark" ? 180 : 0 }}
        transition={{ duration: 0.3, ease: "easeInOut" }}
        className="flex items-center justify-center"
      >
        {theme === "light" ? (
          <Moon className="h-[18px] w-[18px] text-foreground-secondary" />
        ) : (
          <Sun className="h-[18px] w-[18px] text-foreground-secondary" />
        )}
      </motion.div>
      {showLabel && (
        <span className="text-sm text-foreground-secondary">
          {theme === "light" ? "Dark Mode" : "Light Mode"}
        </span>
      )}
    </Button>
  );
});

export default ThemeToggle;
