/** The page marker `crew_show_page` puts in its result (`[page:<hash>:<path>]`); the transcript card reads it. Pure, for both sides. */
export const SHOWN_PAGE = /\[page:([0-9a-f]{32}):([^\]\n]{1,4096})\]/;
