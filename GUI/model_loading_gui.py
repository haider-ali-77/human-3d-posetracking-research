import PySimpleGUI as sg
from itertools import compress
class LoadModel:
    def __init__(self,file_folder_option,convertable_formats,Coordinate_options):
        self.return_dictionary={}
        self.convertable_formats=convertable_formats
        self.Coordinate_options=Coordinate_options
        self.file_folder_option=file_folder_option
    def model_loading(self):
        layout=[
                [sg.Text("Select Model Path")],
                [sg.Text("Allow Model Conversion")],
                [sg.Text("Select Coordinate System")],
                [sg.OptionMenu(values=self.Coordinate_options,key='Coordinate-System')],
                [sg.Button('Ok')]
                ]
        Check_box_list=[]
        for i in range(len(self.convertable_formats)):
            Check_box_list.append(sg.Checkbox(self.convertable_formats[i], size=(10, 1), key='obj-checkbox'+str(i)))
        layout[3:3]=[Check_box_list]
        if self.file_folder_option=='folder':
            layout[1:1] = [[sg.In(size=(25, 1), enable_events=True, key="model-path"),sg.FolderBrowse()]]
        if self.file_folder_option == 'file':
            layout[1:1] = [[sg.In(size=(25, 1), enable_events=True, key="model-path"), sg.FileBrowse()]]
        window = sg.Window('Model Selection', layout)
        while True:
            event, values = window.read()
            if event == sg.WINDOW_CLOSED or event== 'Ok':
                break
        return_dictionary={}
        model_path=values['model-path']
        coordinate_system=values['Coordinate-System']
        return_dictionary['model-path'] =model_path
        all_checkbox=[v for k, v in values.items() if k.startswith('obj-checkbox')]
        print(all_checkbox)
        mapping_with_checkbox_name = list(compress(self.convertable_formats, all_checkbox))
        return_dictionary['convert_formats'] =mapping_with_checkbox_name
        return_dictionary['Coordinate-System'] =coordinate_system
        self.return_dictionary = return_dictionary
        window.close()
        return self.return_dictionary
if __name__ == '__main__':
    obj=LoadModel('file',['obj','dae','abc'],['z-up-right','y-up-right','x-up-right'])
    out_put_dictionary=obj.model_loading()
    print(out_put_dictionary)