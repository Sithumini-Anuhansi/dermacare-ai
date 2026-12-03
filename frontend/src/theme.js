export const colors = {
  teal: '#0AA5B5',
  tealDark: '#078594',
  tealLight: '#E6F7F9',
  navy: '#12306B',
  navyDark: '#0B1F4A',
  bg: '#F5F9FB',
  border: '#E3ECF1',
}

export const antdTheme = {
  token: {
    colorPrimary: colors.teal,
    colorInfo: colors.teal,
    colorTextHeading: colors.navy,
    colorLink: colors.tealDark,
    borderRadius: 10,
    fontFamily:
      "'Inter', system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif",
  },
  components: {
    Layout: { siderBg: '#FFFFFF', bodyBg: colors.bg, headerBg: '#FFFFFF' },
    Menu: {
      itemSelectedBg: colors.tealLight,
      itemSelectedColor: colors.tealDark,
      itemColor: colors.navy,
    },
    Card: { headerFontSize: 16 },
  },
}
