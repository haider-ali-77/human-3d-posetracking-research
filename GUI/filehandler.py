import PySimpleGUI as sg
from direct.showbase import DirectObject


class FileSavePopup(DirectObject.DirectObject):
    def __init__(self, window_name="Save Folder"):
        self.window_name = window_name
        self.layout = [
            [sg.Text("Enter Save Folder Path")],
            [sg.InputText(key="save_path"), sg.FileSaveAs()],
            [sg.OK(), sg.Cancel()],
        ]

        self.window = sg.Window(window_name, self.layout)
        self.continue_update = True

    def update(self):
        event, values = self.window.read(timeout=0)
        if event != "__TIMEOUT__":
            self.window.close()
            self.continue_update = False
            if event == "OK":
                return values["save_path"]
            else:
                return None

    def continue_loop(self):
        return self.continue_update


# event, values = file_browser_window.read()
if __name__ == "__main__":
    win = FileSavePopup()
    while win.continue_loop():
        values = win.update()
    print(values)
