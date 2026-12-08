import React from "react";
import { motion } from "framer-motion";
import type { SuggestionItem } from "@/types/chat";

const SUGGESTIONS: SuggestionItem[] = [
  { icon: "📋", title: "Explain attendance rules", query: "Explain the attendance rules at GRIET" },
  { icon: "📅", title: "Today's timetable", query: "Show today's timetable" },
  { icon: "🎓", title: "Placement policy", query: "What is the placement policy at GRIET?" },
  { icon: "📝", title: "Exam schedule", query: "Show the exam schedule" },
  { icon: "📚", title: "Course syllabus", query: "Show the course syllabus for CSE" },
  { icon: "🏖️", title: "Holiday calendar", query: "Show the holiday calendar" },
];

interface SuggestionCardsProps {
  onSuggestionClick: (query: string) => void;
}

/**
 * Grid of 6 suggestion cards shown in the empty chat state.
 * Responsive: 3×2 on desktop, 2×3 on tablet, 1 column on mobile.
 */
const SuggestionCards = React.memo(function SuggestionCards({
  onSuggestionClick,
}: SuggestionCardsProps) {
  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3 w-full max-w-2xl mx-auto px-6">
      {SUGGESTIONS.map((item, index) => (
        <motion.button
          key={item.title}
          initial={{ opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.3, delay: index * 0.06 }}
          whileHover={{ scale: 1.03, y: -2 }}
          whileTap={{ scale: 0.97 }}
          onClick={() => onSuggestionClick(item.query)}
          className="flex items-center gap-3 p-4 bg-card border border-card-border rounded-[var(--radius-xl)] hover:shadow-md hover:border-primary/30 transition-all duration-200 text-left cursor-pointer group"
        >
          <span className="text-lg shrink-0">{item.icon}</span>
          <span className="text-sm font-medium text-foreground-secondary group-hover:text-foreground transition-colors">
            {item.title}
          </span>
        </motion.button>
      ))}
    </div>
  );
});

export default SuggestionCards;
