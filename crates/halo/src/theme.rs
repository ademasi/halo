//! Palette (README, "TUI design rules"): the terminal's own colors, one
//! meaning each. The accent is palette slot 16 unless `HALO_ACCENT` names
//! another color.

use ratatui::style::{Color, Modifier, Style};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Theme {
    pub accent: Color,
}

impl Default for Theme {
    fn default() -> Self {
        Self {
            accent: Color::Indexed(16),
        }
    }
}

impl Theme {
    pub fn from_env() -> Self {
        Self::with_accent(std::env::var("HALO_ACCENT").ok().as_deref())
    }

    /// `name` is a color name (`yellow`), a palette index (`16`) or `#rrggbb`.
    pub fn with_accent(name: Option<&str>) -> Self {
        name.and_then(|n| n.parse().ok())
            .map_or_else(Self::default, |accent| Self { accent })
    }

    /// The tool itself and live activity: brand dot, cursor, bar fill, keys.
    pub fn accent(&self) -> Style {
        Style::new().fg(self.accent)
    }

    /// Partially done, in progress (text only, never a bar).
    pub fn accent2(&self) -> Style {
        Style::new().fg(Color::Blue)
    }

    pub fn ok(&self) -> Style {
        Style::new().fg(Color::Green)
    }

    pub fn err(&self) -> Style {
        Style::new().fg(Color::Red)
    }

    /// A different action is needed.
    pub fn warn(&self) -> Style {
        Style::new().fg(Color::Yellow)
    }

    /// Secondary text. `White` is ANSI 15, rich's `bright_white`.
    pub fn dim(&self) -> Style {
        Style::new().fg(Color::White)
    }

    /// Empty part of a bar.
    pub fn track(&self) -> Style {
        Style::new().fg(Color::DarkGray)
    }

    pub fn bold(&self) -> Style {
        Style::new().add_modifier(Modifier::BOLD)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accent_override() {
        assert_eq!(Theme::with_accent(None).accent, Color::Indexed(16));
        assert_eq!(Theme::with_accent(Some("yellow")).accent, Color::Yellow);
        assert_eq!(Theme::with_accent(Some("208")).accent, Color::Indexed(208));
        assert_eq!(Theme::with_accent(Some("#f5a97f")).accent, Color::Rgb(0xf5, 0xa9, 0x7f));
        assert_eq!(Theme::with_accent(Some("nope")).accent, Color::Indexed(16));
    }
}
