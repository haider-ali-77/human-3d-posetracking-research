
if __name__ == "__main__":
    from kivy.app import App
    pandaApp = None
else:
    from kivy.core.window import Window # necessary to import for spinners to work
    Window.hide() # otherwise kivy shows another window
    from panda3d_kivy.app import App
    from mainViewer import pandaApp
import json
import os
import uuid

from kivy.uix.tabbedpanel import TabbedPanel
from kivy.uix.dropdown import DropDown
from kivy.uix.button import Button

from kivy.properties import ObjectProperty

# Builder.load_file('gui_assets/ui.kv')

class ZedDropDown(DropDown):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        zed_list = ['cam1','cam2']
        for zed_cam in zed_list:
            btn = Button(text=zed_cam)
            btn.bind(on_release=lambda btn: self.select(btn.text))
            self.add_widget(btn)
        # create a big main button
        mainbutton = Button(text='Hello', size_hint=(None, None))

        # show the dropdown menu when the main button is released
        # note: all the bind() calls pass the instance of the caller (here, the
        # mainbutton instance) as the first argument of the callback (here,
        # dropdown.open.).
        mainbutton.bind(on_release=self.open)
        self.bind(on_select=lambda instance, x: setattr(mainbutton, 'text', x))


class MainUI(TabbedPanel):

    pass


class UIApp(App):
    # zed_cam_list = ObjectProperty(defaultvalue=['camdef','camdef2'])
    def __init__(self, panda_app:pandaApp=None, **kwargs):

        if panda_app is None:
            super().__init__(**kwargs)
        else:
            super().__init__(panda_app, **kwargs)

        self.panda_app_kv = panda_app
        self.calibrationPath = "config/CameraCalibration.json"
        if os.path.isfile(self.calibrationPath):
            with open(self.calibrationPath) as jfile:
                self.calibrationDict = json.load(jfile)
        else:
            self.calibrationDict = {}

    # def setFields(self,**kwargs):

    def build(self):
        self.tabUI = MainUI()
        self.kv_weak_ref_calUI = self.tabUI.ids.calGrid.ids

        return self.tabUI

    def getcamPos(self):

        x, y, z = self.panda_app_kv.camera.getPos(self.panda_app_kv.render)
        return x, y, z

    def getCamDict(self):
        cam_dict = {}
        for key, value in self.kv_weak_ref_calUI.items():
            if key.startswith("cam"):
                camval = value.text
                camkey = key[3:]
                if camval != "":
                    if camkey != "ID":
                        camval = float(camval)
                    cam_dict[key[3:]] = camval
        return cam_dict

    def setFields(self):

        id = self.kv_weak_ref_calUI["camID"].text
        # print(id)

        if id != "" and id in self.calibrationDict:
            cam_dict = self.calibrationDict[id]
            for key, value in self.kv_weak_ref_calUI.items():
                if key.startswith("cam"):
                    camkey = key[3:]
                    if key == "camID":
                        continue
                    if camkey in cam_dict:

                        self.kv_weak_ref_calUI[key].text = str(cam_dict[camkey])
                    else:
                        self.kv_weak_ref_calUI[key].text = ""
        self.place_camera()
    @property
    def get_camera_devices(self):
        devs =  self.panda_app_kv.zed_cam_conn.cam_list
        print('*'*33)
        print(devs)
        return [str(dev) for dev in devs]

    def place_camera(self):
        cam_dict = self.getCamDict()
        if self.panda_app_kv is not None:
            self.panda_app_kv.place_camera(cam_dict)
        # else:

        # print(cam_dict)
        return cam_dict

    def save_camera_config(self):
        cam_dict = self.place_camera()
        ID = cam_dict.pop("ID", uuid.uuid4())
        self.calibrationDict[str(ID)] = cam_dict
        with open(self.calibrationPath, "w") as jfile:
            json.dump(self.calibrationDict, jfile, sort_keys=True, indent=4)

        # print(cam_dict)


if __name__ == "__main__":

    myapp = UIApp()

    myapp.run()
