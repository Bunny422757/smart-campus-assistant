import { useQuery } from "@tanstack/react-query";
import { getTimetableFilters } from "@/services/chatService";

/**
 * Hook to fetch available timetable filter options.
 *
 * NOTE: The backend endpoint GET /metadata/timetable-filters does not exist yet.
 * This query will fail silently and return empty arrays until the endpoint
 * is implemented. See implementation_plan.md §2.
 */
export function useTimetableFilters() {
  const { data, isLoading, error } = useQuery({
    queryKey: ["timetable-filters"],
    queryFn: getTimetableFilters,
    staleTime: 5 * 60 * 1000, // Cache for 5 minutes
    retry: 1, // Only retry once since endpoint may not exist
  });

  return {
    sections: data?.sections ?? [],
    semesters: data?.semesters ?? [],
    isLoading,
    error,
  };
}
