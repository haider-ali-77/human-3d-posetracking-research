
if __name__ == '__main__':
    from kivy.app import App
else:
    from panda3d_kivy.app import App
import kivy
from kivy.uix.label import Label
from kivy.uix.button import Button
from kivy.uix.gridlayout import GridLayout
from kivy.uix.relativelayout import RelativeLayout
from kivy.uix.floatlayout import FloatLayout
from kivy.uix.tabbedpanel import TabbedPanel
from kivy.core.window import Window
from kivy.properties import ObjectProperty
from kivy.lang import Builder
import json
import os
import uuid
# Builder.load_file('gui_assets/ui.kv')

class MainUI(TabbedPanel):
    pass




class UIApp(App):
    def __init__(self,panda_app =  None,**kwargs):
        if panda_app is None:
            super().__init__(**kwargs)
        else:
            super().__init__(panda_app,**kwargs)

        self.panda_app_kv = panda_app
        self.calibrationPath = 'config/CameraCalibration.json'
        if os.path.isfile(self.calibrationPath):
            with open(self.calibrationPath) as jfile:
                self.calibrationDict = json.load(jfile)
        else:
            self.calibrationDict = {}
    
    # def setFields(self,**kwargs):


    
    def build(self):
        self.tabUI =  MainUI()
        self.kv_weak_ref_calUI = self.tabUI.ids.calGrid.ids

        return self.tabUI
    
    def getcamPos(self):
        
        x,y,z = self.panda_app_kv.camera.getPos(self.panda_app_kv.render)
        return x,y,z
    
    def getCamDict(self):
        cam_dict = {}
        for key,value in self.kv_weak_ref_calUI.items():
            if key.startswith('cam'):
                camval = value.text
                camkey = key[3:]
                if camval !='':
                    if camkey != 'ID':
                        camval = float(camval)
                    cam_dict[key[3:]] = camval
        return cam_dict
                
    def setFields(self):
        
        id =  self.kv_weak_ref_calUI['camID'].text
        print(id)
        
        if id !='' and id in self.calibrationDict:
            cam_dict = self.calibrationDict[id]
            for key,value in self.kv_weak_ref_calUI.items():
                if key.startswith('cam'):
                    camkey = key[3:]
                    if key == 'camID':
                        continue
                    if camkey in cam_dict:
                        
                        self.kv_weak_ref_calUI[key].text = str(cam_dict[camkey])
                    else:
                        self.kv_weak_ref_calUI[key].text = ''
        self.place_camera()
                    

            


    def place_camera(self):
        cam_dict = self.getCamDict()
        if self.panda_app_kv is not None:
            self.panda_app_kv.place_camera(cam_dict)
        else:
            
            print(cam_dict)
        return cam_dict


    def save_camera_config(self):
        cam_dict = self.place_camera()
        ID = cam_dict.pop('ID',uuid.uuid4())
        self.calibrationDict[str(ID)] = cam_dict
        with open(self.calibrationPath,'w') as jfile:
            json.dump(self.calibrationDict,jfile,sort_keys=True,indent=4)
        
        
        print(cam_dict)


    
        
if __name__=='__main__':
    

    myapp = UIApp()
    
    myapp.run()
