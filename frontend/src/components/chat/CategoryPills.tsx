import React from "react";
import { ALL_CATEGORIES, CATEGORY_NAMES } from "@/types/chat";

interface CategoryPillsProps {
  selected: string;
  onChange: (category: string) => void;
}

const CategoryPills = React.memo(function CategoryPills({
  selected,
  onChange,
}: CategoryPillsProps) {
  return (
    <div className="w-full overflow-x-auto hide-scrollbar">
      <div className="flex items-center gap-2 py-1">
        {ALL_CATEGORIES.map((category) => {
          const isActive = selected === category;
          return (
            <button
              key={category}
              onClick={() => onChange(category)}
              className={`whitespace-nowrap rounded-lg px-3 py-1.5 text-sm font-medium transition-colors ${
                isActive
                  ? "bg-primary-light text-primary ring-1 ring-inset ring-primary/25"
                  : "border border-transparent text-foreground-muted hover:border-border hover:bg-surface/70 hover:text-foreground"
              }`}
              aria-pressed={isActive}
              aria-label={`Filter by ${CATEGORY_NAMES[category]}`}
            >
              {CATEGORY_NAMES[category]}
            </button>
          );
        })}
      </div>
    </div>
  );
});

export default CategoryPills;
